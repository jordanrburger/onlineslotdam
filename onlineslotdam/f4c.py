"""Pre-registered comparison with outside baselines on the published worlds (first-token scoring).

One scoring path for every arm: each arm produces the pre-norm final residual at every answer
position of every held-out question (prompt arms: a live forward with a hook on the last block;
memory arms: the cached residual plus the gated memory output). `preds_from_resid` turns those into
predictions with the same frozen Head, and `summarize` turns predictions into the published metrics
(first-token free recall averaged over relations; constrained recall for city/job and teacher-forced
exact match for pet). T4 KL for every arm is `kl_rows` on base vs edited logits over the memory's own
20,000 TinyStories positions.

Arms: base, exact_name (name oracle), bm25_k1, bm25_k3, dense_k3 (each ungated and score-gated),
incontext (all stored statements in the prompt; the gated variant uses the bm25_k3 gate), and the
memory (slot_float, slot_ternary) with the settings from `onlineslotdam tune`.

Stages: `tune` (seed 200 only: retrieval configs by hit rate, prompt order, gates at matched damage
T4 KL <= 0.003, consistency checks), `eval` (one JSON per seed), `summary` (pre-registered verdict).
Needs the caches, KeyNets and calibration of `onlineslotdam all` (or cache / import-keys / tune).
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from . import world as W
from .cache import Cache, Views
from .keynet import center_keys, load_keynet, project
from .memory import gate_vec, tern_encode
from .models import ModelSpec, load_model_and_tok, pick_device
from .pipeline import _mem, calib_path
from .scoring import Head

NP_ = W.N_PEOPLE
NF = 3 * NP_
T4_N = 20000
STREAM_N = 16000
DAMAGE_BUDGET = 0.003  # the memory's own pre-registered T4 mean-KL bound
SENT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[a-z0-9]+")
STOP = set("a an the of in on at to is was are be and or as by for with from that this it its s "
           "has have had who whom which what where when how if you your".split())
DENSE_LAYERS = {"gemma3-270m": (6, 12, 17), "qwen25-1.5b": (9, 18, 27)}

VAL_SEED = W.VAL_SEED
EVAL_SEEDS = W.EVAL_SEEDS
BM25_GRID = [(m, b) for m in ("sent", "whole") for b in (1.0, 0.75, 0.3, 0.0)]
GATE_STATS = {"bm25": ("raw", "per_term", "frac_idf", "max_idf"), "dense": ("cos",)}
ORDERS = ("chron", "best_last")
T4_QUERY_TOKENS = 32
LAT_N = 100


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- model context
class Ctx:
    def __init__(self, spec: ModelSpec, dev, smoke: bool = False):
        self.spec, self.tag, self.dev, self.smoke = spec, spec.tag, dev, smoke
        self.tok, self.model = load_model_and_tok(spec, dev)
        self.head = Head(self.model, dev)
        self.has_bos, self.final, self.n_layers = spec.has_bos, spec.final_layer, spec.n_layers
        n = spec.n_layers
        self.dense_layers = DENSE_LAYERS.get(spec.tag, (n // 3, 2 * n // 3, n - 1))
        self.skip = 1 if self.has_bos else 0
        self.bos = [self.tok.bos_token_id] if self.has_bos else []
        self.nl = self.tok.encode("\n", add_special_tokens=False)

    def cache_fn(self, seed):
        return Cache(self.spec, seed)

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- world from the memory's own cache
def load_world(ctx, seed):
    """Everything a seed needs, read from the exact token cache the memory was scored on."""
    c = ctx.cache_fn(seed)
    ids, off, sk = c.ids, c.off, ctx.skip
    dec = lambda x: ctx.tok.decode([int(t) for t in x], skip_special_tokens=True).strip()  # noqa: E731
    stmt, upd, queries, stories = [None] * NF, {}, [], []
    seen = Counter()
    for i, s in enumerate(c.seqs):
        a, b, g = int(off[i]), int(off[i + 1]), s["group"]
        if g == "stmt":
            stmt[s["fact"]] = dec(ids[a + sk:b])
        elif g == "upd":
            upd[s["fact"]] = dec(ids[a + sk:b])
        elif g == "q_held":
            f = s["fact"]
            a0, na = s["a0"], s["na"]
            queries.append({"f": f, "rel": f // NP_, "si": seen[f], "q": [int(t) for t in ids[a + sk:a + a0]],
                            "ans": [int(t) for t in ids[a + a0:a + a0 + na]],
                            "pos": a + a0 - 1 + np.arange(na)})
            seen[f] += 1
    # T3 stream: exactly the 16,000 unrel positions the memory streams over, as text.
    stream_txt, n = [], 0
    for i in c.groups["unrel"]:
        a, b = int(off[i]), int(off[i + 1])
        npos = (b - 1) - (a + sk)
        take = min(npos, STREAM_N - n)
        stream_txt.append(dec(ids[a + sk:a + sk + take + 1]))
        n += take
        if n >= STREAM_N:
            break
    # T4: the memory's 20,000 positions; keep per-story (ids, local positions).
    n = 0
    for i in c.groups["t4"]:
        a, b = int(off[i]), int(off[i + 1])
        local = np.arange(sk, (b - a) - 1)
        take = min(len(local), T4_N - n)
        if take <= 0:
            break
        stories.append({"ids": [int(t) for t in ids[a:b]], "local": local[:take], "glob": a + local[:take]})
        n += take
    if ctx.smoke:
        queries = [q for q in queries if q["f"] % 40 == 0]
        stories = stories[:3]
    meta = c.meta
    upd_facts = sorted(int(f) for f in meta["updates"])
    newt, oldt = {}, {}
    upd_set = set(upd_facts)
    for i, s in enumerate(c.seqs):
        if s["group"] in ("upd", "stmt") and s["fact"] in upd_set:
            t = int(ids[int(off[i]) + s["a0"]])
            (newt if s["group"] == "upd" else oldt)[s["fact"]] = t
    cons = {0: list(meta["city_ids"]), 1: list(meta["job_ids"])}
    return {"seed": seed, "cache": c, "stmt": stmt, "upd": upd, "upd_facts": upd_facts, "newt": newt,
            "oldt": oldt, "queries": queries, "stream": stream_txt, "stories": stories, "cons": cons,
            "people": meta["people"]}


def chunks_of(text, mode):
    if mode == "whole":
        return [text]
    return [x for x in SENT_RE.split(text) if x.strip()]


def build_corpus(world, task, mode):
    """Chronological chunk list: (text, fact, is_fact_chunk). T1: stmt; T2: stmt+upd; T3: stmt+stream."""
    out = []
    for f in range(NF):
        ch = chunks_of(world["stmt"][f], mode)
        for j, x in enumerate(ch):
            out.append((x, f, j == len(ch) - 1))
    if task == "t2":
        for f in world["upd_facts"]:
            ch = chunks_of(world["upd"][f], mode)
            for j, x in enumerate(ch):
                out.append((x, f + 10_000, j == len(ch) - 1))  # f+10000 marks the update sentence
    if task == "t3":
        for s in world["stream"]:
            for x in chunks_of(s, "sent"):
                out.append((x, -1, False))
    return out


# ---------------------------------------------------------------- retrievers
def bm25_tok(t):
    return [w for w in WORD_RE.findall(t.lower()) if w not in STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        toks = [bm25_tok(d) for d in docs]
        self.tsets = [set(t) for t in toks]
        self.N = len(docs)
        self.dl = np.array([len(t) for t in toks], dtype=np.float64)
        self.avg = float(self.dl.mean())
        self.inv, df = {}, Counter()
        for i, t in enumerate(toks):
            for w, c in Counter(t).items():
                df[w] += 1
                self.inv.setdefault(w, []).append((i, c))
        self.idf = {w: math.log((self.N - n + 0.5) / (n + 0.5) + 1.0) for w, n in df.items()}

    def scores(self, q):
        s = np.zeros(self.N)
        for w in set(bm25_tok(q)):
            for i, c in self.inv.get(w, ()):
                s[i] += self.idf[w] * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avg))
        return s

    def max_idf_matched(self, q, i):
        """Largest idf among query terms that occur in document i (rare-word match strength)."""
        m = [self.idf[w] for w in set(bm25_tok(q)) if w in self.tsets[i]]
        return max(m) if m else -1e9

    def qstats(self, q):
        """Normalisers for gate statistics: number of query terms and their maximum attainable score."""
        terms = set(bm25_tok(q))
        mx = max(self.idf.values()) if self.idf else 1.0
        return max(len(terms), 1), max(sum(self.idf.get(w, mx) * (self.k1 + 1) for w in terms), 1e-9)


@torch.no_grad()
def embed_texts(ctx, texts, layers, bs=64):
    """Mean-pooled residual after each block in `layers` (BOS excluded). Returns {layer: (n, D) float32}."""
    ids = [ctx.bos + ctx.enc(t) for t in texts]
    out = {l: torch.zeros(len(ids), ctx.model.config.hidden_size) for l in layers}
    cur = {}
    hs = [ctx.model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: cur.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    try:
        for b0 in range(0, len(order), bs):
            ch = order[b0:b0 + bs]
            T = max(len(ids[i]) for i in ch)
            inp = torch.zeros(len(ch), T, dtype=torch.long)
            msk = torch.zeros(len(ch), T, dtype=torch.long)
            for j, i in enumerate(ch):
                inp[j, :len(ids[i])] = torch.tensor(ids[i])
                msk[j, :len(ids[i])] = 1
            ctx.model.model(input_ids=inp.to(ctx.dev), attention_mask=msk.to(ctx.dev))
            m = msk.clone().float()
            m[:, :ctx.skip] = 0
            for l in layers:
                h = cur[l].float().cpu()
                out[l][ch] = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
    finally:
        for h in hs:
            h.remove()
    return out


class Dense:
    def __init__(self, E_docs, centered):
        self.mu = E_docs.mean(0, keepdim=True) if centered else torch.zeros(1, E_docs.shape[1])
        self.D = F.normalize(E_docs - self.mu, dim=1)

    def scores_batch(self, E_q):
        return (F.normalize(E_q - self.mu, dim=1) @ self.D.T).numpy()


def topk_from_scores(s, k, positive_only):
    idx = np.argsort(-s, kind="stable")[:k]
    return [int(i) for i in idx if (s[i] > 0.0 or not positive_only)]


def arrange(idx, s, order):
    if order == "chron":
        return sorted(idx)
    return sorted(idx, key=lambda i: s[i])  # "best_last": ascending score, best adjacent to the question


# ---------------------------------------------------------------- forward engine (one path for all prompt arms)
class Runner:
    def __init__(self, ctx):
        self.ctx = ctx
        self.memo = {}
        self.forward_tokens = 0

    def _hooked(self, fn):
        cur = {}
        h = self.ctx.model.model.layers[self.ctx.final].register_forward_hook(
            lambda m, i, o: cur.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        try:
            fn()
        finally:
            h.remove()
        return cur["h"]

    @torch.no_grad()
    def resid(self, items, bs=32, past=None, past_len=0, use_memo=True):
        """items: list of (ids, positions). Returns list of (len(positions), D) float32 CPU resid rows.
        With `past` (a prefilled cache), ids are appended after the shared prefix."""
        out = [None] * len(items)
        todo = []
        for j, (ids, pos) in enumerate(items):
            key = (id(past), tuple(ids), tuple(int(p) for p in pos))
            if use_memo and key in self.memo:
                out[j] = self.memo[key]
            else:
                todo.append(j)
        order = sorted(todo, key=lambda j: len(items[j][0]))
        for b0 in range(0, len(order), bs):
            ch = order[b0:b0 + bs]
            T = max(len(items[j][0]) for j in ch)
            inp = torch.zeros(len(ch), T, dtype=torch.long)
            msk = torch.zeros(len(ch), T, dtype=torch.long)
            for r, j in enumerate(ch):
                x = items[j][0]
                inp[r, :len(x)] = torch.tensor(x)
                msk[r, :len(x)] = 1
            self.forward_tokens += int(msk.sum()) + past_len * len(ch)
            if past is None:
                h = self._hooked(lambda: self.ctx.model.model(input_ids=inp.to(self.ctx.dev),
                                                              attention_mask=msk.to(self.ctx.dev)))
            else:
                pk = copy.deepcopy(past)
                if len(ch) > 1:
                    pk.batch_repeat_interleave(len(ch))
                am = torch.cat([torch.ones(len(ch), past_len, dtype=torch.long), msk], 1)
                h = self._hooked(lambda: self.ctx.model.model(input_ids=inp.to(self.ctx.dev),
                                                              attention_mask=am.to(self.ctx.dev),
                                                              past_key_values=pk, use_cache=True))
                del pk
            h = h.float().cpu()
            for r, j in enumerate(ch):
                pos = items[j][1]
                v = h[r, torch.as_tensor(np.asarray(pos), dtype=torch.long)].clone()
                out[j] = v
                if use_memo:
                    self.memo[(id(past), tuple(items[j][0]), tuple(int(p) for p in pos))] = v
        return out

    @torch.no_grad()
    def prefill(self, prefix_ids, chunk=2048):
        from transformers import DynamicCache
        pk = DynamicCache()
        for i in range(0, len(prefix_ids), chunk):
            x = torch.tensor([prefix_ids[i:i + chunk]], device=self.ctx.dev)
            am = torch.ones(1, i + x.shape[1], dtype=torch.long, device=self.ctx.dev)
            self.ctx.model.model(input_ids=x, attention_mask=am, past_key_values=pk, use_cache=True)
        return pk


# ---------------------------------------------------------------- shared scoring
@torch.no_grad()
def preds_from_resid(ctx, queries, resid_rows, cons, Y_rows=None, chunk=256):
    """resid_rows[j]: (na_j, D) pre-norm final residual at the answer positions of query j.
    Returns per-query (top ids array, constrained argmax at first position or -1)."""
    flat = torch.cat(resid_rows)
    if Y_rows is not None:
        flat = flat + torch.cat(Y_rows)
    qi = np.concatenate([[j] * len(r) for j, r in enumerate(resid_rows)])
    ti = np.concatenate([np.arange(len(r)) for r in resid_rows])
    top = np.empty(len(flat), dtype=np.int64)
    cpred = np.full(len(flat), -1, dtype=np.int64)
    rel = np.array([queries[j]["rel"] for j in qi])
    cons_t = {r: torch.as_tensor(v, device=ctx.dev) for r, v in cons.items()}
    for i in range(0, len(flat), chunk):
        lg = ctx.head.logits(flat[i:i + chunk])
        top[i:i + chunk] = lg.argmax(-1).cpu().numpy()
        for r, ct in cons_t.items():
            m = (rel[i:i + chunk] == r) & (ti[i:i + chunk] == 0)
            if m.any():
                mm = torch.from_numpy(m).to(ctx.dev)
                cpred[i:i + chunk][m] = ct[lg[mm][:, ct].argmax(-1)].cpu().numpy()
    res, k = [], 0
    for r in resid_rows:
        res.append((top[k:k + len(r)], int(cpred[k])))
        k += len(r)
    return res


def summarize(queries, preds, J=None, target=None, rels=(0, 1, 2)):
    """Published metrics. free: first-token argmax == target, mean over relations.
    cons: city/job constrained argmax among the 8 options; pet: teacher-forced exact match."""
    J = range(len(queries)) if J is None else J
    fr, co = {r: [] for r in rels}, {r: [] for r in rels}
    for j in J:
        q = queries[j]
        if q["rel"] not in fr:
            continue
        t0 = target[q["f"]] if target is not None else q["ans"][0]
        top, c = preds[j]
        fr[q["rel"]].append(top[0] == t0)
        if q["rel"] in (0, 1):
            co[q["rel"]].append(c == t0)
        else:
            co[q["rel"]].append(bool(np.all(top == np.asarray(q["ans"]))))
    f = [np.mean(fr[r]) for r in rels if fr[r]]
    c = [np.mean(co[r]) for r in rels if co[r]]
    return {"free": float(np.mean(f)), "cons": float(np.mean(c)),
            "free_by_rel": {r: float(np.mean(fr[r])) for r in rels if fr[r]}}


def correct_vec(queries, preds, target=None):
    out = np.zeros(len(queries), dtype=bool)
    for j, q in enumerate(queries):
        t0 = target.get(q["f"], q["ans"][0]) if target is not None else q["ans"][0]
        out[j] = preds[j][0][0] == t0
    return out


@torch.no_grad()
def kl_rows(ctx, Hb, He, chunk=128):
    """sum over rows of KL(base || edited) from pre-norm residual rows. Also counts top-1 changes."""
    kl, chg = 0.0, 0
    for i in range(0, len(Hb), chunk):
        lb = F.log_softmax(ctx.head.logits(Hb[i:i + chunk]), -1)
        le = F.log_softmax(ctx.head.logits(He[i:i + chunk]), -1)
        kl += float((lb.exp() * (lb - le)).sum(-1).sum())
        chg += int((lb.argmax(-1) != le.argmax(-1)).sum())
    return kl, chg


# ---------------------------------------------------------------- prompt construction
def prompt_items(ctx, queries, ctx_texts, J=None):
    """ctx_texts[j]: list of chunk strings (already ordered) or [] for no help."""
    J = range(len(queries)) if J is None else J
    items, ntok = [], []
    for j in J:
        q = queries[j]
        pre = ctx.bos + (ctx.enc("\n".join(ctx_texts[j])) + ctx.nl if ctx_texts[j] else [])
        ids = pre + q["q"] + q["ans"]
        a0 = len(pre) + len(q["q"])
        items.append((ids, np.arange(a0 - 1, a0 - 1 + len(q["ans"]))))
        ntok.append(len(pre) - len(ctx.bos))
    return items, ntok


def story_items(ctx, stories, ctx_texts):
    items = []
    for s, ct in zip(stories, ctx_texts):
        pre = ctx.bos + (ctx.enc("\n".join(ct)) + ctx.nl if ct else [])
        body = s["ids"][ctx.skip:]
        shift = len(pre) - ctx.skip
        items.append((pre + body, s["local"] + shift))
    return items


def t_test_paired(d):
    """One-sided paired t-test H1: mean(d) > 0, df = n-1."""
    from scipy import stats
    d = np.asarray(d, dtype=float)
    if np.allclose(d.std(ddof=1), 0):
        return {"t": float("inf") if d.mean() > 0 else float("-inf"), "p": 0.0 if d.mean() > 0 else 1.0}
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return {"t": float(t), "p": float(stats.t.sf(t, len(d) - 1))}


class Timer:
    def __init__(self, dev):
        self.dev = dev

    def __enter__(self):
        sync(self.dev)
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync(self.dev)
        self.ms = (time.perf_counter() - self.t) * 1000


# ---------------------------------------------------------------- retrieval helpers
class Retr:
    """A configured retriever over one corpus. kind: bm25 | dense."""

    def __init__(self, ctx, corpus, kind, cfg):
        self.corpus, self.kind, self.cfg = corpus, kind, cfg
        texts = [c[0] for c in corpus]
        if kind == "bm25":
            self.ix = BM25(texts, b=cfg["b"])
        else:
            E = embed_texts(ctx, texts, (cfg["layer"],))[cfg["layer"]]
            self.ix = Dense(E, cfg["centered"])
        self.ctx = ctx

    def scores(self, qtexts):
        if self.kind == "bm25":
            return [self.ix.scores(q) for q in qtexts]
        E = embed_texts(self.ctx, qtexts, (self.cfg["layer"],))[self.cfg["layer"]]
        return list(self.ix.scores_batch(E))

    def retrieve(self, qtexts, k, order):
        """Returns (ordered chunk texts per query, {gate statistic: per-query value}, None)."""
        out = []
        top = {g: [] for g in GATE_STATS[self.kind]}
        for q, s in zip(qtexts, self.scores(qtexts)):
            idx = topk_from_scores(s, k, positive_only=(self.kind == "bm25"))
            t = float(s[idx[0]]) if idx else -1e9
            if self.kind == "bm25":
                nt, mx = self.ix.qstats(q)
                top["raw"].append(t)
                top["per_term"].append(t / nt if idx else -1e9)
                top["frac_idf"].append(t / mx if idx else -1e9)
                top["max_idf"].append(self.ix.max_idf_matched(q, idx[0]) if idx else -1e9)
            else:
                top["cos"].append(t)
            out.append([self.corpus[i][0] for i in arrange(idx, s, order)])
        return out, {g: np.array(v) for g, v in top.items()}, None


def qtexts_of(ctx, queries):
    return [ctx.tok.decode(q["q"], skip_special_tokens=True).strip() for q in queries]


def story_qtexts(ctx, stories):
    return [ctx.tok.decode(s["ids"][ctx.skip:ctx.skip + T4_QUERY_TOKENS], skip_special_tokens=True).strip()
            for s in stories]


def exact_name_ctx(world, corpus, queries):
    """Name oracle: every chunk containing the asked person's name as a word, chronological."""
    rx = {}
    out = []
    for q in queries:
        n = world["people"][q["f"] % NP_]
        if n not in rx:
            rx[n] = re.compile(r"\b" + re.escape(n) + r"\b")
        out.append([c[0] for c in corpus if rx[n].search(c[0])])
    return out


def hits(corpus, queries, retr_scores, k):
    h = []
    for q, s in zip(queries, retr_scores):
        idx = topk_from_scores(s, k, positive_only=False)
        h.append(any(corpus[i][1] == q["f"] and corpus[i][2] for i in idx))
    return float(np.mean(h))


# ---------------------------------------------------------------- prompt-arm scoring
def score_prompt(ctx, run, world, ctx_texts, J=None):
    Q = world["queries"]
    J = list(range(len(Q))) if J is None else J
    items, ntok = prompt_items(ctx, Q, ctx_texts, J)
    R = run.resid(items)
    preds = preds_from_resid(ctx, [Q[j] for j in J], R, world["cons"])
    return preds, np.array(ntok)


def t4_prompt(ctx, run, world, story_ctx, base_R):
    """Per-story KL sums when the given contexts are prepended; base_R = no-prefix resid rows."""
    st = world["stories"]
    R = run.resid(story_items(ctx, st, story_ctx), bs=16)
    kls, chg = [], []
    for j in range(len(st)):
        if not story_ctx[j]:
            kls.append(0.0)
            chg.append(0)
            continue
        k, c = kl_rows(ctx, base_R[j], R[j])
        kls.append(k)
        chg.append(c)
    return np.array(kls), np.array(chg)


def t4_summary(kls, chg, open_mask):
    return {"mean_kl": float(kls[open_mask].sum() / T4_N), "top1_changed": float(chg[open_mask].sum() / T4_N),
            "stories_open": float(open_mask.mean())}


def gate_preds(preds_rag, preds_base, top, thr):
    return [pr if t >= thr else pb for pr, pb, t in zip(preds_rag, preds_base, top)]


# ---------------------------------------------------------------- memory arms (settings from `onlineslotdam tune`)
def load_memory_settings(spec: ModelSpec, tuning_path: str):
    tuning = json.load(open(tuning_path))
    calib = torch.load(calib_path(spec), map_location="cpu", weights_only=False)
    return tuning, calib


def slot_arms(ctx, world, mem_settings):
    seed, cache, Q = world["seed"], world["cache"], world["queries"]
    spec, head = ctx.spec, ctx.head
    tuning, calib = mem_settings
    key_seeds = sorted(int(k) for k in calib["mu_s"])
    net_seed = key_seeds[seed % len(key_seeds)]
    V = Views(cache)
    S0 = project(load_keynet(spec, net_seed), cache, spec)
    R0 = F.normalize(cache.Hf.float(), dim=1)
    S = center_keys(S0, calib["mu_s"][str(net_seed)])
    mu_r_init, bg_raw = calib["mu_r_init"], calib["bg_raw"][str(net_seed)]
    cfg_all, tau_surp = tuning["chosen"], tuning["tau_surp"]
    scale = float(cache.st["final_norm_median"])
    st_pos = np.concatenate([V.stmt[f] for f in range(NF)])
    T_st = head.U[torch.as_tensor(cache.ids[st_pos + 1])]
    upd_f = world["upd_facts"]
    upd_pos = np.array([int(V.upd[f][0]) for f in upd_f], dtype=np.int64)
    T_upd = head.U[torch.as_tensor([world["newt"][f] for f in upd_f])]
    q_pos = np.concatenate([q["pos"] for q in Q])
    pos_t4 = np.concatenate([s["glob"] for s in world["stories"]])
    assert np.array_equal(pos_t4, cache.pos("t4")[:len(pos_t4)]), "T4 positions differ from the memory's own"
    assert ctx.smoke or len(pos_t4) == T4_N, "T4 must cover the memory's 20,000 positions"
    pos_un = cache.pos("unrel")[:STREAM_N]
    out = {}
    for name, km, vm, um in (("slot_float", "float", "float", "delta"),
                             ("slot_ternary", "ternary", "ternary", "spike_pesp")):
        ck = cfg_all[km]
        thr_s0, thr_bg = ck["read"]["thr_s0"], ck["read"]["thr_bg"]
        alpha = ck["read"]["b"] * scale
        upd_kw = ({k: ck["spike_1shot"][k] for k in ("beta_e", "theta_sp", "eta_sp")} if um == "spike_pesp" else {})
        if km == "float":
            S_e, S0_e, bg_e = S, S0, bg_raw
        else:
            S_e, S0_e, bg_e = tern_encode(S, spec.k_s), tern_encode(S0, spec.k_s), tern_encode(bg_raw, spec.k_s)
        mem = _mem(spec, mu_r_init, km, vm, um, bg_e, thr_bg,
                   tau_s_m=ck["match"]["tau_s_m"], tau_r_m=ck["match"]["tau_r_m"], **upd_kw)
        t0 = time.time()
        mem.write_batch(S_e[st_pos], R0[st_pos], S0_e[st_pos], T_st, st_pos)
        write_s = time.time() - t0

        def read_preds(m):
            Y, fam, _ = m.read(S_e[q_pos], R0[q_pos], S0_e[q_pos])
            Yg = gate_vec(Y, fam, thr_s0) * alpha
            rows, Yrows, k = [], [], 0
            for q in Q:
                n = len(q["pos"])
                rows.append(cache.hf(q["pos"]))
                Yrows.append(Yg[k:k + n])
                k += n
            return preds_from_resid(ctx, Q, rows, world["cons"], Y_rows=Yrows), float((Yg.norm(dim=1) > 0).float().mean())

        p1, open1 = read_preds(mem)
        Y4, f4_, _ = mem.read(S_e[pos_t4], R0[pos_t4], S0_e[pos_t4])
        Yg4 = gate_vec(Y4, f4_, thr_s0) * alpha
        op = (Yg4.norm(dim=1) > 0).numpy()
        Hb = cache.hf(pos_t4)
        kl, chg = kl_rows(ctx, Hb[op], Hb[op] + Yg4[op]) if op.any() else (0.0, 0)
        t4 = {"mean_kl": kl / T4_N, "top1_changed": chg / T4_N, "gate_open": float(op.mean())}
        m2 = mem.clone()
        m2.write_batch(S_e[upd_pos], R0[upd_pos], S0_e[upd_pos], T_upd, upd_pos)
        p2, _ = read_preds(m2)
        m3 = mem.clone()
        base_loss = head.score(cache.hf(pos_un), cache.ids[pos_un + 1], chunk=256)["loss"]
        for ci in np.where(base_loss > tau_surp)[0]:  # published surprise-gated stream writes
            p = int(pos_un[ci])
            Y1, fam1, _ = m3.read(S_e[p:p + 1], R0[p:p + 1], S0_e[p:p + 1])
            yg1 = gate_vec(Y1, fam1, thr_s0) * alpha
            le = float(base_loss[ci]) if float(yg1.norm()) == 0.0 else float(
                head.score(cache.hf(np.array([p])), np.array([cache.ids[p + 1]]), yg1, chunk=256)["loss"][0])
            if le > tau_surp:
                m3.write_one(S_e[p], R0[p], S0_e[p], head.U[int(cache.ids[p + 1])], p)
        p3, _ = read_preds(m3)
        # read latency: one query at a time on CPU, as deployed
        lat = []
        for j in list(range(0, len(Q), max(1, len(Q) // LAT_N)))[:LAT_N]:
            pp = Q[j]["pos"][:1]
            t = time.perf_counter()
            mem.read(S_e[pp], R0[pp], S0_e[pp])
            lat.append((time.perf_counter() - t) * 1000)
        out[name] = {"preds": {"t1": p1, "t2": p2, "t3": p3}, "t4": t4, "slots": int(mem.m), "slots_t3": int(m3.m),
                     "t1_gate_open": open1, "read_ms": float(np.median(lat)), "write_s_t1": write_s, "key_seed": net_seed}
        log(f"  {name}: slots={mem.m} t4={t4['mean_kl']:.5f}")
    return out


# ---------------------------------------------------------------- latency (bs=1, same machine)
def latency_prompt(ctx, run, world, ctx_texts, retr_fn=None):
    Q = world["queries"]
    J = list(range(0, len(Q), max(1, len(Q) // LAT_N)))[:LAT_N]
    ms = []
    for j in J:
        with Timer(ctx.dev) as tm:
            ct = retr_fn(j) if retr_fn else ctx_texts[j]
            items, _ = prompt_items(ctx, Q, {j: ct}, [j])
            run.resid(items, bs=1, use_memo=False)
        ms.append(tm.ms)
    return float(np.median(ms))


# ---------------------------------------------------------------- tune (seed 200)
def tune(ctx, run, out_dir):
    w = load_world(ctx, VAL_SEED)
    Q = w["queries"]
    qt = qtexts_of(ctx, Q)
    out = {"model": ctx.tag, "val_seed": VAL_SEED}
    # 1. retrieval-only grid by hit@k (no LM in the loop)
    grid = {"bm25": [], "dense": []}
    for mode, b in BM25_GRID:
        corp = build_corpus(w, "t1", mode)
        r = Retr(ctx, corp, "bm25", {"mode": mode, "b": b})
        sc = r.scores(qt)
        grid["bm25"].append({"mode": mode, "b": b, "hit1": hits(corp, Q, sc, 1), "hit3": hits(corp, Q, sc, 3)})
    for mode in ("sent", "whole"):
        corp = build_corpus(w, "t1", mode)
        Ed = embed_texts(ctx, [c[0] for c in corp], ctx.dense_layers)
        Eq = embed_texts(ctx, qt, ctx.dense_layers)
        for layer in ctx.dense_layers:
            for cen in (False, True):
                sc = list(Dense(Ed[layer], cen).scores_batch(Eq[layer]))
                grid["dense"].append({"mode": mode, "layer": layer, "centered": cen,
                                      "hit1": hits(corp, Q, sc, 1), "hit3": hits(corp, Q, sc, 3)})
    out["grid"] = grid
    pick = lambda g, key: max(g, key=lambda d: d[key])  # noqa: E731
    cfg = {"bm25_k1": dict(pick(grid["bm25"], "hit1")), "bm25_k3": dict(pick(grid["bm25"], "hit3")),
           "dense_k3": dict(pick(grid["dense"], "hit3"))}
    log("retrieval picks", cfg)
    # 2. harness consistency: base arm via live forward vs the memory's cached residuals
    items, _ = prompt_items(ctx, Q, [[] for _ in Q])
    Rlive = run.resid(items)
    p_live = preds_from_resid(ctx, Q, Rlive, w["cons"])
    p_cache = preds_from_resid(ctx, Q, [w["cache"].hf(q["pos"]) for q in Q], w["cons"])
    agree = float(np.mean([a[0][0] == b[0][0] for a, b in zip(p_live, p_cache)]))
    maxdiff = float(max((a - w["cache"].hf(q["pos"])).abs().max() for a, q in zip(Rlive, Q)))
    out["consistency"] = {"top1_agree_live_vs_cache": agree, "max_abs_resid_diff": maxdiff,
                          "base_free_live": summarize(Q, p_live)["free"],
                          "base_free_cache": summarize(Q, p_cache)["free"]}
    log("consistency", out["consistency"])
    base_c = correct_vec(Q, p_live)
    # 3. ordering (LM in the loop) for k=3 arms; 4. gates on seed-200 T4
    st = w["stories"]
    sq = story_qtexts(ctx, st)
    base_story_R = run.resid(story_items(ctx, st, [[] for _ in st]), bs=16)
    for arm in ("bm25_k1", "bm25_k3", "dense_k3"):
        c = cfg[arm]
        kind, k = arm.split("_")[0], int(arm[-1])
        corp = build_corpus(w, "t1", c["mode"])
        r = Retr(ctx, corp, kind, c)
        best = None
        for order in (ORDERS if k > 1 else ("chron",)):
            ctxs, top, _ = r.retrieve(qt, k, order)
            preds, _ = score_prompt(ctx, run, w, ctxs)
            fr = summarize(Q, preds)["free"]
            c.setdefault("order_scores", {})[order] = fr
            if best is None or fr > best[0]:
                best = (fr, order, preds, top)
        c["order"] = best[1]
        preds, top = best[2], best[3]
        rag_c = correct_vec(Q, preds)
        sctx, stop, _ = r.retrieve(sq, k, c["order"])
        kls, chg = t4_prompt(ctx, run, w, sctx, base_story_R)
        per_stat = {}
        for g in GATE_STATS[kind]:
            cands = np.unique(np.concatenate([[-1e9], top[g], stop[g], [1e9]]))
            rows = []
            for thr in cands:
                t1 = float(np.where(top[g] >= thr, rag_c, base_c).mean())
                kl = float(kls[stop[g] >= thr].sum() / T4_N)
                rows.append((thr, t1, kl))
            ok = [x for x in rows if x[2] <= DAMAGE_BUDGET]
            thr, t1g, klg = max(ok, key=lambda x: (x[1], -x[2], -x[0]))
            per_stat[g] = {"thr": float(thr), "t1_free_gated_firsttoken_all": t1g, "t4_kl_gated": klg,
                           "query_pass_rate": float((top[g] >= thr).mean()),
                           "story_open_rate": float((stop[g] >= thr).mean()),
                           "thr_is_extreme": bool(thr <= -1e8 or thr >= 1e8)}
        gstat = max(per_stat, key=lambda g: per_stat[g]["t1_free_gated_firsttoken_all"])
        c["gate"] = dict(per_stat[gstat], stat=gstat, by_stat=per_stat,
                         t1_free_ungated_firsttoken_all=float(rag_c.mean()), t4_kl_ungated=float(kls.sum() / T4_N))
        log(arm, c)
    out["cfg"] = cfg
    names = set(w["people"])
    out["exact_name_story_hits"] = int(sum(any(n in ctx.tok.decode(s["ids"]) for n in names) for s in st))
    # 5. in-context KV-cache check on a ~4k-token prefix (prefix cache vs one full forward)
    pre = ctx.bos + ctx.enc("\n".join(w["stmt"][:160])) + ctx.nl
    pk = run.prefill(pre)
    qs = Q[:8]
    it_c = [(q["q"] + q["ans"], np.arange(len(q["q"]) - 1, len(q["q"]) - 1 + len(q["ans"]))) for q in qs]
    Rc = run.resid(it_c, bs=4, past=pk, past_len=len(pre))
    it_f = [(pre + q["q"] + q["ans"], np.arange(len(pre) + len(q["q"]) - 1, len(pre) + len(q["q"]) - 1 + len(q["ans"])))
            for q in qs]
    Rf = run.resid(it_f, bs=1)
    lc = torch.cat([ctx.head.logits(x) for x in Rc])
    lf = torch.cat([ctx.head.logits(x) for x in Rf])
    Rn = run.resid([(ctx.bos + q["q"] + q["ans"], np.arange(len(ctx.bos) + len(q["q"]) - 1,
                                                            len(ctx.bos) + len(q["q"]) - 1 + len(q["ans"]))) for q in qs])
    ln = torch.cat([ctx.head.logits(x) for x in Rn])
    out["kv_check"] = {"prefix_tokens": len(pre), "max_abs_logit_diff": float((lc - lf).abs().max()),
                       "max_abs_logit_diff_vs_no_prefix": float((ln - lf).abs().max()),
                       "argmax_agree": float((lc.argmax(-1) == lf.argmax(-1)).float().mean())}
    log("kv_check", out["kv_check"])
    run.memo.clear()
    json.dump(out, open(os.path.join(out_dir, f"tune_{ctx.tag}.json"), "w"), indent=1, default=float)
    return out


# ---------------------------------------------------------------- eval one seed
def eval_seed(ctx, run, seed, tcfg, mem_settings, out_dir, skip_incontext=False):
    run.memo.clear()
    w = load_world(ctx, seed)
    Q = w["queries"]
    qt = qtexts_of(ctx, Q)
    upd = set(w["upd_facts"])
    J_u = [j for j, q in enumerate(Q) if q["f"] in upd]
    J_r = [j for j, q in enumerate(Q) if q["f"] not in upd]
    st = w["stories"]
    sq = story_qtexts(ctx, st)
    preds, t4, cost, extra = {}, {}, {}, {}
    t_start = time.time()

    base, _ = score_prompt(ctx, run, w, [[] for _ in Q])
    for t in ("t1", "t2", "t3"):
        preds[("base", t)] = base
    t4["base"] = {"mean_kl": 0.0, "top1_changed": 0.0, "stories_open": 0.0}
    base_story_R = run.resid(story_items(ctx, st, [[] for _ in st]), bs=16)
    cost["base"] = {"added_tokens": 0.0, "ms": latency_prompt(ctx, run, w, [[] for _ in Q])}
    log(f"s{seed} base done")

    corpora = {}

    def corpus(task, mode):
        if (task, mode) not in corpora:
            corpora[(task, mode)] = build_corpus(w, task, mode)
        return corpora[(task, mode)]

    for t in ("t1", "t2", "t3"):
        cx = exact_name_ctx(w, corpus(t, "sent"), Q)
        preds[("exact_name", t)], ntok = score_prompt(ctx, run, w, cx)
        if t == "t1":
            cost["exact_name"] = {"added_tokens": float(ntok.mean()), "ms": latency_prompt(ctx, run, w, cx)}
    t4["exact_name"] = {"mean_kl": 0.0, "top1_changed": 0.0, "stories_open": 0.0,
                        "note": "no person name occurs in the T4 stories, so nothing is prepended"}
    log(f"s{seed} exact_name done")

    for arm in ("bm25_k1", "bm25_k3", "dense_k3"):
        c = tcfg[arm]
        kind, k = arm.split("_")[0], int(arm[-1])
        thr, gs = c["gate"]["thr"], c["gate"]["stat"]
        for t in ("t1", "t2", "t3"):
            r = Retr(ctx, corpus(t, c["mode"]), kind, c)
            cx, topd, _ = r.retrieve(qt, k, c["order"])
            top = topd[gs]
            p, ntok = score_prompt(ctx, run, w, cx)
            preds[(arm, t)] = p
            preds[(arm + "_gated", t)] = gate_preds(p, base, top, thr)
            fact_chunk = lambda f: chunks_of(w["stmt"][f], c["mode"])[-1]  # noqa: E731
            extra[(arm, t)] = {"gate_pass": float((top >= thr).mean()),
                               "fact_chunk_in_ctx": float(np.mean([fact_chunk(q["f"]) in cc for q, cc in zip(Q, cx)]))}
            if t == "t1":
                r1 = r
                cost[arm] = {"added_tokens": float(ntok.mean()),
                             "added_tokens_gated": float(np.where(top >= thr, ntok, 0).mean())}
                cost[arm]["ms"] = latency_prompt(ctx, run, w, None,
                                                 retr_fn=lambda j, r1=r1: r1.retrieve([qt[j]], k, c["order"])[0][0])
        r = Retr(ctx, corpus("t1", c["mode"]), kind, c)
        sctx, stopd, _ = r.retrieve(sq, k, c["order"])
        stop = stopd[gs]
        kls, chg = t4_prompt(ctx, run, w, sctx, base_story_R)
        t4[arm] = t4_summary(kls, chg, np.ones(len(st), dtype=bool))
        t4[arm + "_gated"] = t4_summary(kls, chg, stop >= thr)
        log(f"s{seed} {arm} done ({time.time() - t_start:.0f}s)")

    # in-context: every stored statement (raw, chronological) before each question
    if not skip_incontext:
        for t in ("t1", "t2"):
            texts = [w["stmt"][f] for f in range(NF)] + ([w["upd"][f] for f in w["upd_facts"]] if t == "t2" else [])
            pre = ctx.bos + ctx.enc("\n".join(texts)) + ctx.nl
            with Timer(ctx.dev) as tp:
                pk = run.prefill(pre)
            it = [(q["q"] + q["ans"], np.arange(len(q["q"]) - 1, len(q["q"]) - 1 + len(q["ans"]))) for q in Q]
            R = run.resid(it, bs=4, past=pk, past_len=len(pre))
            preds[("incontext", t)] = preds_from_resid(ctx, Q, R, w["cons"])
            if t == "t1":
                ms = []
                for j in list(range(0, len(Q), max(1, len(Q) // 20)))[:20]:
                    with Timer(ctx.dev) as tm:
                        run.resid([it[j]], bs=1, past=pk, past_len=len(pre), use_memo=False)
                    ms.append(tm.ms)
                cost["incontext"] = {"added_tokens": float(len(pre) - len(ctx.bos)), "prefill_ms": tp.ms,
                                     "ms": float(np.median(ms)),
                                     "note": "ms = one question on the prefilled cache (cache copy included)"}
                sit = [(s["ids"][ctx.skip:], s["local"] - ctx.skip) for s in st]
                Rs = run.resid(sit, bs=4, past=pk, past_len=len(pre))
                kls, chg = [], []
                for j in range(len(st)):
                    a, b = kl_rows(ctx, base_story_R[j], Rs[j])
                    kls.append(a)
                    chg.append(b)
                kls, chg = np.array(kls), np.array(chg)
                t4["incontext"] = t4_summary(kls, chg, np.ones(len(st), dtype=bool))
                rg = Retr(ctx, corpus("t1", tcfg["bm25_k3"]["mode"]), "bm25", tcfg["bm25_k3"])
                _, stopd, _ = rg.retrieve(sq, 3, "chron")
                g3 = tcfg["bm25_k3"]["gate"]
                t4["incontext_gated"] = t4_summary(kls, chg, stopd[g3["stat"]] >= g3["thr"])
            del pk
            run.memo.clear()
        for t in ("t1", "t2"):
            rg = Retr(ctx, corpus(t, tcfg["bm25_k3"]["mode"]), "bm25", tcfg["bm25_k3"])
            _, topd, _ = rg.retrieve(qt, 3, "chron")
            g3 = tcfg["bm25_k3"]["gate"]
            preds[("incontext_gated", t)] = gate_preds(preds[("incontext", t)], base, topd[g3["stat"]], g3["thr"])
        n3 = len(ctx.enc("\n".join([w["stmt"][f] for f in range(NF)] + w["stream"])))
        extra[("incontext", "t3")] = {"note": "not run: prompt exceeds the 32,768-token context", "prompt_tokens": n3}
        log(f"s{seed} incontext done ({time.time() - t_start:.0f}s)")

    for name, d in slot_arms(ctx, w, mem_settings).items():
        for t in ("t1", "t2", "t3"):
            preds[(name, t)] = d["preds"][t]
        t4[name] = d["t4"]
        cost[name] = {"added_tokens": 0.0, "ms": cost["base"]["ms"] + d["read_ms"], "read_ms": d["read_ms"],
                      "note": "ms = base forward (bs=1) + one CPU memory read; KeyNet projection not timed"}
        extra[(name, "info")] = {k: v for k, v in d.items() if k not in ("preds", "t4")}
    log(f"s{seed} slots done ({time.time() - t_start:.0f}s)")

    # metrics, all from the same summarize()
    arms = sorted({a for a, _ in preds})
    res = {}
    for a in arms:
        m = {}
        if (a, "t1") in preds:
            m["t1"] = summarize(Q, preds[(a, "t1")])
        if (a, "t2") in preds:
            p = preds[(a, "t2")]
            m["t2"] = {"over_new": summarize(Q, p, J_u, w["newt"], rels=(0, 1))["free"],
                       "over_old": summarize(Q, p, J_u, w["oldt"], rels=(0, 1))["free"],
                       "untouched_free": summarize(Q, p, J_r)["free"]}
        if (a, "t3") in preds:
            m["t3"] = summarize(Q, preds[(a, "t3")])
            m["t3"]["retention"] = m["t3"]["free"] / max(m["t1"]["free"], 1e-9)
        m["t4"] = t4.get(a)
        ab = a.replace("_gated", "")
        m["cost"] = cost.get(ab)
        if a.endswith("_gated") and ab in cost and "added_tokens_gated" in cost[ab]:
            m["cost"] = dict(cost[ab], added_tokens=cost[ab]["added_tokens_gated"])
        m["per_query_t1_correct"] = correct_vec(Q, preds[(a, "t1")]).astype(int).tolist() if (a, "t1") in preds else None
        res[a] = m
    out = {"model": ctx.tag, "seed": seed, "device": str(ctx.dev), "arms": res,
           "extra": {f"{k[0]}|{k[1]}": v for k, v in extra.items()}, "secs": time.time() - t_start,
           "forward_tokens": run.forward_tokens}
    json.dump(out, open(os.path.join(out_dir, f"eval_{ctx.tag}_s{seed}.json"), "w"), default=float)
    log(f"s{seed} saved: " + " | ".join(f"{a}={res[a]['t1']['free']:.3f}" for a in arms if "t1" in res[a]))
    return out


# ---------------------------------------------------------------- aggregation and the pre-registered decision rule
ARMS = ("base", "exact_name", "bm25_k1", "bm25_k1_gated", "bm25_k3", "bm25_k3_gated", "dense_k3",
        "dense_k3_gated", "incontext", "incontext_gated", "slot_float", "slot_ternary")
METRICS = {"t1.free": ("t1", "free"), "t1.cons": ("t1", "cons"), "t2.new": ("t2", "over_new"),
           "t2.old": ("t2", "over_old"), "t2.unt": ("t2", "untouched_free"), "t3.free": ("t3", "free"),
           "t3.ret": ("t3", "retention"), "t4.kl": ("t4", "mean_kl"), "t4.top1": ("t4", "top1_changed"),
           "tokens": ("cost", "added_tokens"), "ms": ("cost", "ms")}
NA = {("incontext", "t3.free"), ("incontext", "t3.ret"), ("incontext_gated", "t3.free"),
      ("incontext_gated", "t3.ret")}  # pre-registered: exceeds the 32k context, reported N/A
MARGIN, ALPHA, NULL_BAND, WORSE_BAND = 0.05, 0.05, 0.02, 0.05
PRIMARY_BASELINE = "bm25_k3_gated"
RETRIEVAL_GATED = ("bm25_k1_gated", "bm25_k3_gated", "dense_k3_gated")


def _get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return None
        d = d[k]
    return d


def _paired(d):
    from scipy import stats
    d = np.asarray(d, float)
    sd = d.std(ddof=1)
    if sd == 0:
        return {"mean": float(d.mean()), "t": None, "p": 0.0 if d.mean() > 0 else 1.0}
    t = d.mean() / (sd / np.sqrt(len(d)))
    return {"mean": float(d.mean()), "t": float(t), "p": float(stats.t.sf(t, len(d) - 1)),
            "n_pos": int((d > 0).sum()), "per_seed": [float(x) for x in d]}


def aggregate(tag, out_dir, seeds=EVAL_SEEDS):
    """Never drops a pre-specified output: a missing seed, arm or metric is written as MISSING and the
    verdict becomes INCOMPLETE instead of being computed on what is left."""
    per = {}
    for s in seeds:
        p = os.path.join(out_dir, f"eval_{tag}_s{s}.json")
        per[s] = json.load(open(p)) if os.path.exists(p) else None
    tab, missing = {}, []
    for a in ARMS:
        tab[a] = {}
        for m, path in METRICS.items():
            if (a, m) in NA:
                tab[a][m] = "N/A"
                continue
            vals = [_get(per[s], ("arms", a) + path) if per[s] else None for s in seeds]
            if any(v is None for v in vals):
                tab[a][m] = "MISSING"
                missing.append(f"{a}:{m}")
                continue
            tab[a][m] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                         "per_seed": vals}
    out = {"model": tag, "table": tab, "missing": missing,
           "devices": sorted({per[s]["device"] for s in seeds if per[s]})}
    if missing or len(seeds) < 2:
        out["verdict"] = "INCOMPLETE"
        return out
    sf = np.array(tab["slot_float"]["t1.free"]["per_seed"])
    h1 = _paired(sf - np.array(tab[PRIMARY_BASELINE]["t1.free"]["per_seed"]))
    dmg_slot = tab["slot_float"]["t4.kl"]["mean"]
    dmg_base = tab[PRIMARY_BASELINE]["t4.kl"]["mean"]
    out["h1"] = dict(h1, slot_t4=dmg_slot, baseline_t4=dmg_base,
                     matched_damage=bool(dmg_slot <= DAMAGE_BUDGET and dmg_base <= DAMAGE_BUDGET))
    best = max(RETRIEVAL_GATED, key=lambda a: tab[a]["t1.free"]["mean"])
    gap = _paired(sf - np.array(tab[best]["t1.free"]["per_seed"]))
    t2gap = tab["slot_float"]["t2.new"]["mean"] - tab[best]["t2.new"]["mean"]
    t3gap = tab["slot_float"]["t3.free"]["mean"] - tab[best]["t3.free"]["mean"]
    out["null_check"] = {"best_retrieval": best, "t1_gap": gap, "t2_new_gap": t2gap, "t3_gap": t3gap}
    if h1["mean"] >= MARGIN and h1["p"] < ALPHA and out["h1"]["matched_damage"]:
        v = "WIN: memory beats BM25 k=3 (gated) on T1 at matched damage"
    elif gap["mean"] <= NULL_BAND and t2gap <= WORSE_BAND and t3gap <= WORSE_BAND:
        v = f"NULL: memory adds nothing over retrieval ({best})"
    elif h1["mean"] <= -MARGIN:
        v = "LOSS: BM25 k=3 (gated) beats the memory on T1"
    else:
        v = "INCONCLUSIVE under the pre-registered rules"
    if h1["mean"] >= MARGIN and h1["p"] < ALPHA and not out["h1"]["matched_damage"]:
        v = "WIN ON RECALL, DAMAGE NOT MATCHED (see h1.slot_t4 / baseline_t4)"
    out["verdict"] = v
    return out


def _fmt(x, pct=True, nd=1):
    if isinstance(x, str):
        return x
    v = x["mean"]
    return f"{100 * v:.{nd}f}" if pct else (f"{v:.4f}" if v < 1 and v != 0 and nd == 1 else f"{v:.0f}")


def markdown(agg):
    t = agg["table"]
    hdr = ("| Arm | T1 free | T1 cons | T2 new / old / unt | T3 free (ret) | T4 KL | +tokens | ms/q |\n"
           "|---|---:|---:|:-:|:-:|---:|---:|---:|\n")
    rows = []
    for a in ARMS:
        r = t[a]
        t3 = "N/A" if r["t3.free"] == "N/A" else f"{_fmt(r['t3.free'])} ({_fmt(r['t3.ret'])})"
        rows.append(f"| `{a}` | {_fmt(r['t1.free'])} | {_fmt(r['t1.cons'])} | {_fmt(r['t2.new'])} / {_fmt(r['t2.old'])} / "
                    f"{_fmt(r['t2.unt'])} | {t3} | {_fmt(r['t4.kl'], False)} | {_fmt(r['tokens'], False, 0)} | "
                    f"{_fmt(r['ms'], False)} |")
    return hdr + "\n".join(rows) + "\n"


def summary(tag, out_dir, seeds=EVAL_SEEDS):
    agg = aggregate(tag, out_dir, seeds)
    path = os.path.join(out_dir, "summary_f4c.json")
    allout = json.load(open(path)) if os.path.exists(path) else {}
    allout[tag] = agg
    json.dump(allout, open(path, "w"), indent=1)
    md = markdown(agg)
    open(os.path.join(out_dir, f"table_{tag}.md"), "w").write(md)
    log(f"{tag}: {agg['verdict']}")
    print(md, flush=True)
    return agg


# ---------------------------------------------------------------- entry point
def run(spec: ModelSpec, stage="all", seeds=EVAL_SEEDS, out_dir="runs/f4c", memory_tuning=None,
        skip_incontext=False, smoke=False):
    """stage: tune | eval | summary | all. memory_tuning: the tuning JSON written by `onlineslotdam tune`."""
    os.makedirs(out_dir, exist_ok=True)
    if stage == "summary":
        return summary(spec.tag, out_dir, seeds)
    torch.set_num_threads(4)
    dev = pick_device()
    ctx = Ctx(spec, dev, smoke=smoke)
    rn = Runner(ctx)
    log(f"f4c {spec.tag} on {dev}")
    if stage in ("tune", "all"):
        tune(ctx, rn, out_dir)
    if stage in ("eval", "all"):
        tcfg = json.load(open(os.path.join(out_dir, f"tune_{spec.tag}.json")))["cfg"]
        mem = load_memory_settings(spec, memory_tuning or os.path.join("runs", f"tuning_{spec.tag}.json"))
        for s in seeds:
            eval_seed(ctx, rn, s, tcfg, mem, out_dir, skip_incontext=skip_incontext)
    if stage == "all":
        summary(spec.tag, out_dir, seeds)
