"""Scoring through the frozen readout (final norm + unembedding), and the four test suites.

T1  recall: every fact written once from its statement; queried on the statement itself
    (ident), the same template without filler (same), and three held-out templates (held).
    held_free = first answer token is the model's top-1 over the whole vocabulary;
    held_cons = top-1 among the eight candidate answers (city/job), or exact match of every
    answer token (pet names).
T2  one-shot overwrite of 120 city/job facts with a new answer: over_new (new answer recalled),
    over_old (stale answer still recalled), untouched (the other facts survive).
T2-noise  half of those facts get the new answer three times; the other half get a single
    distractor with a fake answer: over_new, distract_keep (old answer kept), distract_corrupt.
T3  16k tokens of unrelated prose streamed in after T1 with a surprise-gated write rule; held_free
    afterwards (retention) and how many prose writes the background filter refused.
T4  20k tokens of unrelated prose read with the full memory attached: mean KL to the unedited
    model, relative loss rise, fraction of top-1 tokens changed, and fraction of positions where
    the read gate opened.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

from . import world as W


class Head:
    """Frozen final norm + unembedding, scored in model dtype, returned in float32."""

    def __init__(self, model, device):
        self.norm, self.lm = model.model.norm, model.lm_head
        self.dev = device
        self.dtype = next(self.lm.parameters()).dtype
        Wt = model.lm_head.weight.detach().float().cpu()
        self.U = Wt / Wt.norm(dim=1, keepdim=True)   # unit unembedding rows: the memory's values

    @torch.no_grad()
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm(self.norm(h.to(device=self.dev, dtype=self.dtype))).float()

    @torch.no_grad()
    def score(self, Hf, tgt, Y=None, chunk: int = 256):
        loss, top = [], []
        for i in range(0, len(Hf), chunk):
            h = torch.as_tensor(Hf[i:i + chunk]).float()
            if Y is not None:
                h = h + Y[i:i + chunk]
            lg = self.logits(h)
            t = torch.as_tensor(tgt[i:i + chunk]).to(self.dev)
            loss.append(F.cross_entropy(lg, t, reduction="none").cpu())
            top.append(lg.argmax(-1).cpu())
        return {"loss": torch.cat(loss).numpy(), "top": torch.cat(top).numpy()}


def mean_rels(ev_view, rels=W.RELS) -> float:
    return float(np.mean([ev_view[r]["free"] for r in rels if r in ev_view]))


def mean_cons(ev_view, rels=W.RELS) -> float:
    return float(np.mean([ev_view[r]["cons"] if "cons" in ev_view[r] else ev_view[r]["em"] for r in rels if r in ev_view]))


def fact_rows(V, facts, views=("ident", "same", "held")):
    rows = []
    for f in facts:
        for v, seqs in V.queries(f).items():
            if v not in views:
                continue
            for si, p_arr in enumerate(seqs):
                for ti, x in enumerate(p_arr):
                    rows.append((int(x), f, v, si, ti))
    return rows


@torch.no_grad()
def score_facts(head: Head, cache, V, rows, Yg, truth=None, views=("ident", "same", "held")):
    pos = np.array([r[0] for r in rows], dtype=np.int64)
    tgt = cache.ids[pos + 1].copy()
    if truth:
        for j, r in enumerate(rows):
            if r[1] in truth and r[4] == 0:
                tgt[j] = truth[r[1]]
    Hf = cache.hf(pos)
    n = len(rows)
    top = np.empty(n, dtype=np.int64)
    cons_tok = np.empty(n, dtype=np.int64)
    cons_t = {rel_i: torch.as_tensor(cid, device=head.dev) for rel_i, cid in V.cons.items()}
    row_rel = np.array([V.rel[x[1]] for x in rows])
    for i in range(0, n, 256):
        h = Hf[i:i + 256]
        if Yg is not None:
            h = h + Yg[i:i + 256]
        lg = head.logits(h)
        top[i:i + 256] = lg.argmax(-1).cpu().numpy()
        rel_b = row_rel[i:i + 256]
        for rel_i, ct in cons_t.items():
            m = rel_b == rel_i
            if m.any():
                cons_tok[i:i + 256][m] = ct[lg[torch.from_numpy(m).to(head.dev)][:, ct].argmax(-1)].cpu().numpy()
    ok = top == tgt
    consok = cons_tok == tgt
    res = {}
    for v in views:
        res[v] = {}
        for rel_i, rel in enumerate(W.RELS):
            first = [j for j, x in enumerate(rows) if x[2] == v and x[4] == 0 and V.rel[x[1]] == rel_i]
            if not first:
                continue
            d = {"free": float(ok[first].mean()), "n": len(first)}
            if rel_i in V.cons:
                d["cons"] = float(consok[first].mean())
            else:
                byseq = {}
                for j, x in enumerate(rows):
                    if x[2] == v and V.rel[x[1]] == rel_i:
                        byseq.setdefault((x[1], x[3]), []).append(ok[j])
                d["em"] = float(np.mean([all(z) for z in byseq.values()]))
            res[v][rel] = d
    return res


@torch.no_grad()
def t4_base(head: Head, cache, pos_t4):
    Hf = cache.hf(pos_t4)
    tgt = cache.ids[pos_t4 + 1]
    sc = head.score(Hf, tgt, chunk=256)
    return {"Hf": Hf, "tgt": tgt, "loss": sc["loss"], "top": sc["top"]}


@torch.no_grad()
def t4_kl(head: Head, base, Yg, max_exact_open: int = 6000):
    n_tot = len(base["tgt"])
    open_mask = Yg.norm(dim=1) > 0
    n_open = int(open_mask.sum())
    if n_open == 0:
        return {"loss_rise_rel": 0.0, "top1_changed": 0.0, "gate_open": 0.0, "mean_kl": 0.0}
    if n_open > max_exact_open:   # far outside any acceptable regime; report as a failure without scoring
        return {"loss_rise_rel": 1.0, "top1_changed": n_open / n_tot, "gate_open": n_open / n_tot, "mean_kl": 1.0}
    idx = torch.nonzero(open_mask, as_tuple=False).squeeze(1)
    Hf_o, Y_o = base["Hf"][idx], Yg[idx]
    t_o = torch.as_tensor(base["tgt"][idx.numpy()]).to(head.dev)
    b_top = torch.as_tensor(base["top"][idx.numpy()])
    b_loss = base["loss"][idx.numpy()]
    loss_diff, top_chg, kl_sum = 0.0, 0, 0.0
    for i in range(0, n_open, 256):
        hb = Hf_o[i:i + 256]
        lg_b = head.logits(hb)
        lg_e = head.logits(hb + Y_o[i:i + 256])
        e_loss = F.cross_entropy(lg_e, t_o[i:i + 256], reduction="none").cpu().numpy()
        loss_diff += float((e_loss - b_loss[i:i + 256]).sum())
        top_chg += int((lg_e.argmax(-1).cpu() != b_top[i:i + 256]).sum())
        lp_b, lp_e = F.log_softmax(lg_b, -1), F.log_softmax(lg_e, -1)
        kl_sum += float((lp_b.exp() * (lp_b - lp_e)).sum(-1).sum())
    return {"loss_rise_rel": loss_diff / max(float(base["loss"].sum()), 1e-12), "top1_changed": top_chg / n_tot,
            "gate_open": n_open / n_tot, "mean_kl": kl_sum / n_tot}


def key_geometry(V, S, R) -> dict:
    """Mean cosine of held-out query keys to statement keys: same fact (c_para), same relation /
    other person for the subject key (c_rel), same person / other relation for the relation key (c_cross)."""
    allf = list(range(len(W.RELS) * W.N_PEOPLE))
    ps = np.array([int(V.stmt[f][0]) for f in allf])
    ph = np.array([int(V.held[f][0][0]) for f in allf])
    rel_ids = torch.tensor([f // W.N_PEOPLE for f in allf])
    per_ids = torch.tensor([f % W.N_PEOPLE for f in allf])
    m_rel = (rel_ids[:, None] == rel_ids[None, :]) & (per_ids[:, None] != per_ids[None, :])
    m_cross = (per_ids[:, None] == per_ids[None, :]) & (rel_ids[:, None] != rel_ids[None, :])
    Os, Or = S[ph] @ S[ps].T, R[ph] @ R[ps].T
    return {"subj": {"c_para": float(torch.diagonal(Os).mean()), "c_rel": float(Os[m_rel].mean())},
            "rel": {"c_para": float(torch.diagonal(Or).mean()), "c_cross": float(Or[m_cross].mean())}}


def noise_stream(cache, V, seed):
    """T2 / T2-noise layout. Returns (upd_facts, rest_facts, persistent, distracted, new, old, fake, stream)."""
    allf = list(range(len(W.RELS) * W.N_PEOPLE))
    upd_facts = sorted(int(f) for f in cache.meta["updates"])
    rest_facts = [f for f in allf if f not in set(upd_facts)]
    newt = {f: int(cache.ids[V.upd[f][0] + 1]) for f in upd_facts}
    oldt = {f: int(cache.ids[V.stmt[f][0] + 1]) for f in upd_facts}
    rng = random.Random(900 + seed)
    p_fs, d_fs = upd_facts[::2], upd_facts[1::2]
    fake_t = {f: rng.choice([c for c in (cache.meta["city_ids"] if f < W.N_PEOPLE else cache.meta["job_ids"])
                             if c != oldt[f] and c != newt[f]]) for f in d_fs}
    stream = []
    for f in upd_facts:
        if f in p_fs:
            p = int(V.upd[f][0])
            stream += [(p, newt[f])] * 3          # the true update, three times
        else:
            stream.append((int(V.held[f][0][0]), fake_t[f]))   # one distractor with a fake answer
    rng.shuffle(stream)
    return upd_facts, rest_facts, p_fs, d_fs, newt, oldt, fake_t, stream


def agg_dict(dicts):
    out = {}
    for k in dicts[0]:
        v0 = dicts[0][k]
        if isinstance(v0, dict):
            out[k] = agg_dict([d[k] for d in dicts])
        elif isinstance(v0, (int, float)):
            out[k] = round(float(np.mean([d[k] for d in dicts])), 4)
    return out
