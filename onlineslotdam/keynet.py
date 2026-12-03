"""KeyNet: a small causal attention pool that turns key-layer residuals into a subject key.

At every position it attends (causally) over earlier whitened residuals with a learned 64-dim
query/key and projects the pooled vector to a 320-dim unit key. It is trained only on the
key-training world (nine relations the evaluation never uses) with a multi-positive InfoNCE loss
(the same person under other lead-ins, templates and relations is a positive) plus a penalty that
keeps generic prose away from stored subjects.
"""
from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import world as W
from .cache import Cache, Views, whitener, world_dir
from .models import ModelSpec, pick_device, workspace


class KeyNet(nn.Module):
    def __init__(self, d_model: int, key_dim: int = 320):
        super().__init__()
        self.Wq = nn.Linear(d_model, 64, bias=False)
        self.Wk = nn.Linear(d_model, 64, bias=False)
        self.Ps = nn.Linear(d_model, key_dim, bias=False)

    def forward(self, X: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """X (B, T, d) whitened residuals without BOS. Returns unit subject keys (B, T, key_dim)."""
        _, Tn, _ = X.shape
        Xn = F.normalize(X, dim=-1)
        causal = torch.tril(torch.ones(Tn, Tn, dtype=torch.bool, device=X.device))
        m = causal[None] if mask is None else (causal[None] & mask[:, None, :].bool())
        att = (self.Wq(Xn) @ self.Wk(Xn).transpose(1, 2)) * 8.0
        att = att.masked_fill(~m, -1e9)
        return F.normalize(self.Ps(torch.softmax(att, dim=-1) @ Xn), dim=-1)

    def load_any(self, state: dict) -> "KeyNet":
        """Load a state dict, ignoring the unused relation projection some checkpoints carry."""
        self.load_state_dict({k: v for k, v in state.items() if not k.startswith("Pr")})
        return self.eval()


def adapter_path(spec: ModelSpec, seed: int) -> str:
    return os.path.join(workspace(spec), "adapters", f"k_attn_s{seed}.pt")


def load_keynet(spec: ModelSpec, seed: int) -> KeyNet:
    blob = torch.load(adapter_path(spec, seed), map_location="cpu", weights_only=True)
    return KeyNet(spec.d_model).load_any(blob["state"])


def _pad(X, off, idx, dev):
    lens = [int(off[i + 1] - off[i]) for i in idx]
    out = torch.zeros(len(idx), max(lens), X.shape[1])
    mask = torch.zeros(len(idx), max(lens))
    for j, i in enumerate(idx):
        out[j, :lens[j]] = torch.from_numpy(X[int(off[i]):int(off[i + 1])].astype(np.float32))
        mask[j, :lens[j]] = 1
    return out.to(dev), mask.to(dev), torch.tensor(lens) - 1


def multi_pos_nce(sim, pos, temp):
    """-log(sum over positives exp / sum over all exp), averaged over rows that have a positive."""
    lg = sim / temp
    num = torch.logsumexp(lg.masked_fill(~pos, -1e9), 1)
    return (torch.logsumexp(lg, 1) - num)[pos.any(1)].mean()


@torch.no_grad()
def project(net: KeyNet, cache: Cache, spec: ModelSpec) -> torch.Tensor:
    """Raw unit subject key S0 for every cached position (BOS rows stay zero)."""
    mu, Wh = whitener(cache.st)
    drop = 1 if spec.has_bos else 0
    S = torch.zeros(len(cache.ids), net.Ps.out_features, dtype=torch.float32)
    order = sorted(range(len(cache.off) - 1), key=lambda i: int(cache.off[i + 1] - cache.off[i]))
    for b in range(0, len(order), 256):
        chunk = order[b:b + 256]
        lens = [int(cache.off[i + 1] - cache.off[i]) - drop for i in chunk]
        Xb = torch.zeros(len(chunk), max(lens), spec.d_model, dtype=torch.float32)
        mask = torch.zeros(len(chunk), max(lens), dtype=torch.float32)
        for j, i in enumerate(chunk):
            a0 = int(cache.off[i]) + drop
            Xb[j, :lens[j]] = (cache.hk(slice(a0, a0 + lens[j])) - mu) @ Wh
            mask[j, :lens[j]] = 1.0
        s = net(Xb, mask)
        for j, i in enumerate(chunk):
            a0 = int(cache.off[i]) + drop
            S[a0:a0 + lens[j]] = s[j, :lens[j]]
    return F.normalize(S, dim=1)


def center_keys(X0: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return F.normalize(X0 - mu, dim=1)


def train_keynet(spec: ModelSpec, seed: int, steps: int = 1500, lr: float = 1e-3, log=print) -> dict:
    """Train one KeyNet on the key-training world; report subject-key geometry on the tuning world."""
    dev = pick_device()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    kc = world_dir(spec, "ktrain")
    X = np.load(os.path.join(kc, "X.npy"), mmap_mode="r")
    off = np.load(os.path.join(kc, "off.npy"))
    meta = json.load(open(os.path.join(kc, "world.json")))
    seqs, n_people = meta["seqs"], meta["n_people"]
    by = {}
    for i, s in enumerate(seqs):
        by.setdefault((s["rel"], s["person"]), {"stmt": [], "q": []})[s["kind"]].append(i)

    c200 = Cache(spec, W.VAL_SEED)
    mu, Wh = whitener(c200.st)
    drop = 1 if spec.has_bos else 0
    gen = [((c200.hk(np.arange(int(c200.off[i]) + drop, int(c200.off[i + 1]))) - mu) @ Wh)
           for i in c200.groups["gen"][:256]]

    net = KeyNet(spec.d_model).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = random.Random(seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        rels = rng.sample(range(len(W.TRAIN_RELS)), 6)
        ppl = rng.sample(range(n_people), 64)
        facts = [(r, p) for r in rels for p in ppl]
        s1 = [rng.choice(by[f]["stmt"]) for f in facts]
        # per fact: one statement, one question, and the other statement (another lead-in and template)
        idx = s1 + [rng.choice(by[f]["q"]) for f in facts] + [
            [j for j in by[f]["stmt"] if j != i][0] for f, i in zip(facts, s1)]
        Xb, mask, last = _pad(X, off, idx, dev)
        s = net(Xb, mask)[torch.arange(len(idx)), last]
        n = len(facts)
        per = torch.tensor([f[1] for f in facts] * 3, device=dev)
        eye = torch.eye(3 * n, dtype=torch.bool, device=dev)
        l_sub = multi_pos_nce((s @ s.T).masked_fill(eye, -1), (per[:, None] == per[None]) & ~eye, 0.05)
        gi = rng.sample(range(len(gen)), 16)
        gl = [len(gen[i]) for i in gi]
        G = torch.zeros(16, max(gl), spec.d_model)
        gm = torch.zeros(16, max(gl))
        for j, i in enumerate(gi):
            G[j, :gl[j]], gm[j, :gl[j]] = gen[i], 1
        gs = net(G.to(dev), gm.to(dev))
        # generic prose must not look like any stored subject
        l_gen = torch.relu(gs[gm.bool().to(dev)] @ s.T - 0.3).max(1).values.mean()
        loss = l_sub + l_gen
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps:
            log(f"  [keynet s{seed}] step={step} l_sub={float(l_sub):.4f} l_gen={float(l_gen):.4f} ({time.time() - t0:.1f}s)")

    os.makedirs(os.path.dirname(adapter_path(spec, seed)), exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "arch": "attn", "d_model": spec.d_model},
               adapter_path(spec, seed))

    # Subject-key check on the tuning world (relations the KeyNet never saw).
    net.eval().cpu()
    S0 = project(net, c200, spec)
    V = Views(c200)
    nf = len(W.RELS) * W.N_PEOPLE
    ps = np.array([int(V.stmt[f][0]) for f in range(nf)])
    ph = np.array([int(V.held[f][0][0]) for f in range(nf)])
    S = center_keys(S0, S0[ps].mean(0))
    Os = S[ph] @ S[ps].T
    rel_ids = torch.tensor([f // W.N_PEOPLE for f in range(nf)])
    per_ids = torch.tensor([f % W.N_PEOPLE for f in range(nf)])
    m_rel = (rel_ids[:, None] == rel_ids[None]) & (per_ids[:, None] != per_ids[None])
    top1 = float(((Os.argmax(1) % W.N_PEOPLE) == torch.arange(nf) % W.N_PEOPLE).float().mean())
    return {"c_para": round(float(torch.diagonal(Os).mean()), 4), "c_rel": round(float(Os[m_rel].mean()), 4),
            "subj_top1_240": round(top1, 4), "secs": round(time.time() - t0, 2)}


def import_released(spec: ModelSpec, repo: str, seeds=(0, 1, 2)) -> list[str]:
    """Copy the KeyNets of a released checkpoint repo into this workspace (instead of training)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    out = []
    for s in seeds:
        state = load_file(hf_hub_download(repo, f"checkpoints/k_attn_s{s}.safetensors"))
        net = KeyNet(spec.d_model).load_any(state)
        os.makedirs(os.path.dirname(adapter_path(spec, s)), exist_ok=True)
        torch.save({"state": net.state_dict(), "arch": "attn", "d_model": spec.d_model, "source": repo},
                   adapter_path(spec, s))
        out.append(adapter_path(spec, s))
    return out
