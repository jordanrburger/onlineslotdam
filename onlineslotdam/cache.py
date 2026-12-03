"""Activation caches.

The memory reads keys from the residual stream and adds its output to the residual stream after
the last block, before the final norm. Nothing downstream of the memory feeds back into the
blocks, so every experiment runs on activations cached once per world with plain forward passes.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from . import world as W
from .models import ModelSpec, workspace


@torch.no_grad()
def run_acts(model, ids_list, device, layers, store_dtype, bs: int = 64):
    """Residual stream after each block in `layers` for every token. Returns {layer: [tensor (T_i, D)]}."""
    store = {l: [None] * len(ids_list) for l in layers}
    cur = {}
    handles = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: cur.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    order = sorted(range(len(ids_list)), key=lambda i: len(ids_list[i]))
    try:
        for b in range(0, len(order), bs):
            chunk = order[b:b + bs]
            T = max(len(ids_list[i]) for i in chunk)
            inp = torch.zeros(len(chunk), T, dtype=torch.long)
            mask = torch.zeros(len(chunk), T, dtype=torch.long)
            for j, i in enumerate(chunk):
                inp[j, :len(ids_list[i])] = torch.tensor(ids_list[i])
                mask[j, :len(ids_list[i])] = 1
            model.model(input_ids=inp.to(device), attention_mask=mask.to(device))
            for l in layers:
                h = cur[l].to(store_dtype).cpu()
                for j, i in enumerate(chunk):
                    store[l][i] = h[j, :len(ids_list[i])].clone()
    finally:
        for h in handles:
            h.remove()
    return store


def world_dir(spec: ModelSpec, seed) -> str:
    return os.path.join(workspace(spec), "cache", f"seed{seed}")


def build_whiten(spec: ModelSpec, model, tok, dev, stories) -> str:
    """Mean/covariance of key-layer residuals and the median final-residual norm, on generic prose."""
    path = os.path.join(workspace(spec), "whiten.npz")
    if os.path.exists(path):
        return path
    os.makedirs(workspace(spec), exist_ok=True)
    lo, hi = W.STORY_RANGES["whiten"]
    ids = [tok(s.replace("\n", " ").strip()).input_ids[:W.STORY_TOKENS] for s in stories[lo:hi]]
    ids = [x for x in ids if len(x) >= 16]
    skip = 1 if spec.has_bos else 0
    n = 0
    S = np.zeros(spec.d_model, dtype=np.float64)
    SS = np.zeros((spec.d_model, spec.d_model), dtype=np.float64)
    norms = []
    for b in range(0, len(ids), 64):
        a = run_acts(model, ids[b:b + 64], dev, (spec.key_layer, spec.final_layer), spec.torch_dtype)
        hk = torch.cat([v[skip:] for v in a[spec.key_layer]]).float().numpy().astype(np.float64)
        hf = torch.cat([v[skip:] for v in a[spec.final_layer]]).float().numpy().astype(np.float64)
        S += hk.sum(0)
        SS += hk.T @ hk
        n += len(hf)
        norms.append(np.linalg.norm(hf, axis=1))
    mu = S / n
    np.savez(path, mu=mu, C=SS / n - np.outer(mu, mu), n=n,
             final_norm_median=float(np.median(np.concatenate(norms))))
    return path


def whitener(st, shrink: float = 0.01):
    w, V = np.linalg.eigh(st["C"])
    w = np.maximum(w, 0) + shrink * w.mean()
    return torch.tensor(st["mu"], dtype=torch.float32), torch.tensor((V / np.sqrt(w)) @ V.T, dtype=torch.float32)


def build_world_cache(spec: ModelSpec, seed: int, model, tok, dev, stories) -> str:
    cdir = world_dir(spec, seed)
    if os.path.exists(os.path.join(cdir, "world.json")):
        return cdir
    os.makedirs(cdir, exist_ok=True)
    meta, seqs = W.make_world(seed, tok, stories)
    acts = run_acts(model, [s["ids"] for s in seqs], dev, (spec.key_layer, spec.final_layer), spec.torch_dtype)
    off = np.cumsum([0] + [len(s["ids"]) for s in seqs])
    torch.save(torch.cat(acts[spec.key_layer]), os.path.join(cdir, "H_key.pt"))
    torch.save(torch.cat(acts[spec.final_layer]), os.path.join(cdir, "H_final.pt"))
    np.save(os.path.join(cdir, "ids.npy"), np.concatenate([np.asarray(s["ids"]) for s in seqs]))
    np.save(os.path.join(cdir, "off.npy"), off)
    for s in seqs:
        s.pop("ids")
    json.dump({"meta": meta, "seqs": seqs}, open(os.path.join(cdir, "world.json"), "w"))
    return cdir


def build_keytrain_cache(spec: ModelSpec, model, tok, dev, stories, n_people: int = 600) -> str:
    """Whitened key-layer residuals of the key-training world (float16 on disk)."""
    kc = world_dir(spec, "ktrain")
    if os.path.exists(os.path.join(kc, "world.json")):
        return kc
    os.makedirs(kc, exist_ok=True)
    # Names used by the tuning and evaluation worlds never appear in key training.
    taken = set()
    for s in (W.VAL_SEED,) + W.EVAL_SEEDS:
        meta, _ = W.make_world(s, tok, stories)
        taken |= set(meta["people"]) | {a.strip() for a in meta["answers"]["pet"]}
    seqs, ids_list = W.make_keytrain_world(tok, stories, n_people=n_people, taken=taken)
    acts = run_acts(model, ids_list, dev, (spec.key_layer,), spec.torch_dtype)
    mu, Wh = whitener(np.load(os.path.join(workspace(spec), "whiten.npz")))
    drop = 1 if spec.has_bos else 0
    X = np.concatenate([((a[drop:].float() - mu) @ Wh).numpy().astype(np.float16) for a in acts[spec.key_layer]])
    np.save(os.path.join(kc, "X.npy"), X)
    np.save(os.path.join(kc, "off.npy"), np.cumsum([0] + [s["len"] - drop for s in seqs]))
    json.dump({"seqs": seqs, "n_people": n_people}, open(os.path.join(kc, "world.json"), "w"))
    return kc


def build_all(spec: ModelSpec, model, tok, dev, stories, seeds=W.EVAL_SEEDS, log=print):
    build_whiten(spec, model, tok, dev, stories)
    log(f"  whiten.npz ready ({spec.tag})")
    for s in (W.VAL_SEED,) + tuple(seeds):
        build_world_cache(spec, s, model, tok, dev, stories)
        log(f"  world seed {s} ready")
    build_keytrain_cache(spec, model, tok, dev, stories)
    log("  key-training world ready")


class Cache:
    """One cached world: key-layer and final-layer residuals for every token of every sequence."""

    def __init__(self, spec: ModelSpec, seed: int):
        self.spec = spec
        cdir = world_dir(spec, seed)
        w = json.load(open(os.path.join(cdir, "world.json")))
        self.meta, self.seqs = w["meta"], w["seqs"]
        self.Hk = torch.load(os.path.join(cdir, "H_key.pt"), map_location="cpu", weights_only=True)
        self.Hf = torch.load(os.path.join(cdir, "H_final.pt"), map_location="cpu", weights_only=True)
        self.ids = np.load(os.path.join(cdir, "ids.npy"))
        self.off = np.load(os.path.join(cdir, "off.npy"))
        self.st = np.load(os.path.join(workspace(spec), "whiten.npz"))
        self.groups = {}
        for i, s in enumerate(self.seqs):
            self.groups.setdefault(s["group"], []).append(i)

    def pos(self, group: str, need_next: bool = True):
        """Global positions of a group's tokens (position p predicts token p+1), BOS dropped."""
        drop = 1 if self.spec.has_bos else 0
        out = []
        for i in self.groups[group]:
            a, b = int(self.off[i]), int(self.off[i + 1])
            out.append(np.arange(a + drop, b - (1 if need_next else 0)))
        return np.concatenate(out)

    def hk(self, pos):
        return self.Hk[pos].float()

    def hf(self, pos):
        return self.Hf[pos].float()


class Views:
    """Positions that predict each fact's first answer token, by view (statement, same template, held-out)."""

    def __init__(self, cache: Cache):
        nf = len(W.RELS) * W.N_PEOPLE
        self.stmt, self.same, self.upd = [None] * nf, [None] * nf, {}
        self.held = [[] for _ in range(nf)]
        for i, s in enumerate(cache.seqs):
            if s["fact"] < 0:
                continue
            p = int(cache.off[i]) + s["a0"] - 1 + np.arange(s["na"])
            g, f = s["group"], s["fact"]
            if g == "stmt":
                self.stmt[f] = p
            elif g == "q_same":
                self.same[f] = p
            elif g == "q_held":
                self.held[f].append(p)
            else:
                self.upd[f] = p
        self.rel = np.repeat(np.arange(len(W.RELS)), W.N_PEOPLE)
        self.cons = {0: cache.meta["city_ids"], 1: cache.meta["job_ids"]}

    def queries(self, f: int):
        return {"ident": [self.stmt[f]], "same": [self.same[f]], "held": self.held[f]}
