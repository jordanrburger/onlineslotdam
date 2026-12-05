"""Pre-registered comparison with a trained sentence encoder and latest-value dedup, scored on
generated text (Qwen2.5-1.5B-Instruct).

Extends the first-token harness (`onlineslotdam.f4c`). New here:
  * fact worlds at three scales (about 100, 1,000 and 5,000 facts), built with the published world
    recipe but a variable number of people, a sampled evaluation set and a fixed set of
    hard-paraphrase question templates;
  * a sentence encoder (BAAI/bge-*-en-v1.5, CLS pooling, unit norm) over sentence chunks;
  * greedy generation (up to 8 new tokens) for every arm, the memory included, scored by normalised
    exact match of the continuation's leading words (multi-token answers count). First-token
    correctness from the first decoding step is kept as a secondary score.

Every arm goes through `generate`; the memory arm differs only by adding its gated read-out to the
final residual at each decoded position (the published read path).

Arms: base, exact_name (name oracle), bm25_k3 (+gated), emb_k (+gated), emb_supersede_oracle (+gated;
keeps only the latest statement per person and relation), emb_recency (+gated; chronological top-k
with an instruction that the later statement is correct), slot_float (the memory), and the
exploratory slot_float_readonce (memory read at the first decoded position only).
Probes: held (T1, held-out template), hard (T1, hard paraphrase), upd (T2 new/old), untouched (T2),
t3 (recall with the distractor stream in the corpus / written to memory), T4 KL, cost.

Stages: build (world caches), tune (seed 200 at 1k: encoder, query instruction, k, order, gates at
matched damage), eval (one JSON per scale and seed), summary (pre-registered verdict).
Needs the Qwen2.5-1.5B caches, KeyNets and calibration of `onlineslotdam all` (or cache / import-keys / tune).
"""
from __future__ import annotations

import json
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import f4c as C
from . import world as W
from .cache import Cache as _Cache
from .cache import run_acts, whitener
from .cache import world_dir as main_world_dir
from .keynet import center_keys, load_keynet, project
from .memory import gate_vec
from .models import ModelSpec, pick_device, workspace
from .pipeline import _mem

SCALES = {"100": 34, "1k": 334, "5k": 1667}  # people per world; facts = 3 x people (102 / 1,002 / 5,001)
UPD_FRAC = 0.25          # share of people whose city and job are corrected (published: 60 of 240)
EVAL_PER_REL = 200       # evaluation facts per relation (all facts when the world is smaller)
UPD_EVAL_PER_REL = 100   # of which corrected facts, for city and job
MAX_NEW = 8
MAX_SLOTS = 16384        # capacity setting only (the package default 8,192 is below a 5k world's need)
VAL_SEED = W.VAL_SEED
EVAL_SEEDS = W.EVAL_SEEDS
TUNE_SCALE = "1k"
KS = (1, 3, 5)
KS_RECENCY = (3, 5)
ORDERS = ("chron", "best_last")
BM25_REF = {"mode": "sent", "b": 1.0, "order": "best_last", "k": 3}  # the tuned Qwen BM25 k=3 config of f4c
LAT_N = 30

# Hard-paraphrase question templates. Fixed before any scored run. Chosen so that no content word
# (after the BM25 stop list) is shared with any of the ten published templates of the relation.
HARD_TEMPLATES = {
    "city": ["{n}'s permanent residence is located in",
             "Letters addressed to {n} get delivered to",
             "The metropolis {n} resides in is"],
    "job": ["{n} is employed full-time as a",
            "The career {n} chose is that of a",
            "On a résumé, {n}'s job title reads"],
    "pet": ["The canine companion of {n} answers to",
            "{n}'s hound responds whenever someone shouts",
            "Living with {n} is a four-legged friend known as"],
}
RECENCY_NOTE = ("Note: the statements below are listed in the order they were made. "
                "When two statements disagree, the later one is correct.")
EMBEDDERS = {"bge-small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
             "bge-base": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a")}
EMB_GATE_STATS = ("cos", "margin", "z", "bm25_per_term")
BGE_QUERY_INSTR = "Represent this sentence for searching relevant passages: "
log = C.log


def check_hard_templates():
    """Assert the hard templates share no non-stop content word with the published templates."""
    out = {}
    for rel, hts in HARD_TEMPLATES.items():
        pub = set()
        for t in W.TEMPLATES[rel]:
            pub |= set(C.bm25_tok(t.replace("{n}", " ")))
        for t in hts:
            ov = set(C.bm25_tok(t.replace("{n}", " "))) & pub
            out[t] = sorted(ov)
            assert not ov, (rel, t, ov)
    return out


# ---------------------------------------------------------------- names the KeyNet trained on
def ktrain_names(spec, tok):
    """Reproduce the key-training names (world.make_keytrain_world) so test worlds can exclude them."""
    rng = random.Random(11)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    closed = {r: [w for w in W.CLOSED[r] if len(enc(w)) == 1] for r in W.TRAIN_RELS if r in W.CLOSED}
    taken = W.taken_names([main_world_dir(spec, s) for s in (VAL_SEED,) + EVAL_SEEDS])
    names = set()
    n_open = sum(r not in closed for r in W.TRAIN_RELS)
    while len(names) < 600 * (1 + n_open):
        x = W.person_name(rng)
        if x not in taken:
            names.add(x)
    return names


# ---------------------------------------------------------------- world (published recipe, variable size)
def make_world(seed, n_people, tok, stories, exclude):
    """The published world construction with n_people people, corrections for UPD_FRAC of people (city
    and job), held and hard questions as text, and a sampled evaluation set. Only statement and
    correction sequences are returned for caching; questions are scored live."""
    rng = random.Random(f"f4d-{seed}-{n_people}")
    names = set()
    while len(names) < 2 * n_people:
        x = W.person_name(rng)
        if x not in exclude:
            names.add(x)
    names = sorted(names)
    rng.shuffle(names)
    people, pets = names[:n_people], names[n_people:]
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    ans = {}
    for rel, words in (("city", W.CITIES), ("job", W.JOBS)):
        a = [i % 8 for i in range(n_people)]
        rng.shuffle(a)
        ans[rel] = [words[i] for i in a]
    ans["pet"] = [" " + p for p in pets]
    split = {}
    for rel in W.RELS:
        order = list(range(10))
        rng.shuffle(order)
        split[rel] = {"stmt": order[:7], "held": order[7:]}
    fill = W.filler_sentences(stories)
    rng.shuffle(fill)
    fill_it = iter(fill)
    dot = enc(".")
    seqs, stmt_text, stmt_t, qs = [], {}, {}, {}
    nf = 3 * n_people

    def add(group, prompt, answer, fact, var):
        ids = tok(prompt).input_ids
        a = enc(answer)
        seqs.append({"group": group, "ids": ids + a + dot, "a0": len(ids), "na": len(a), "fact": fact, "var": var})
        return prompt + answer + "."

    for r, rel in enumerate(W.RELS):
        for p in range(n_people):
            f = r * n_people + p
            t = rng.choice(split[rel]["stmt"])
            stmt_t[f] = t
            body = W.TEMPLATES[rel][t].format(n=people[p])
            stmt_text[f] = add("stmt", next(fill_it) + " " + body, ans[rel][p], f, t)
            th = rng.choice(split[rel]["held"])
            hh = rng.randrange(len(HARD_TEMPLATES[rel]))
            qs[f] = {"held": W.TEMPLATES[rel][th].format(n=people[p]),
                     "hard": HARD_TEMPLATES[rel][hh].format(n=people[p]), "held_t": th, "hard_t": hh}
    updates, upd_text = {}, {}
    n_u = max(1, round(UPD_FRAC * n_people))
    for r, rel in enumerate(W.RELS[:2]):
        words = W.CITIES if rel == "city" else W.JOBS
        for p in rng.sample(range(n_people), n_u):
            f = r * n_people + p
            new = rng.choice([w for w in words if w != ans[rel][p]])
            t = rng.choice([t for t in split[rel]["stmt"] if t != stmt_t[f]])
            updates[f] = new
            upd_text[f] = add("upd", next(fill_it) + " " + W.TEMPLATES[rel][t].format(n=people[p]), new, f, t)
    ev, ev_upd = [], []
    for r, rel in enumerate(W.RELS):
        fs = [r * n_people + p for p in range(n_people)]
        if n_people <= EVAL_PER_REL:
            pick = fs
            ev_upd += [f for f in fs if f in updates]
        else:
            up = [f for f in fs if f in updates]
            uu = rng.sample(up, min(UPD_EVAL_PER_REL, len(up))) if up else []
            rest = rng.sample([f for f in fs if f not in updates], EVAL_PER_REL - len(uu))
            pick = sorted(uu + rest)
            ev_upd += uu
        ev += pick
    meta = {"seed": seed, "n_people": n_people, "nf": nf, "people": people, "answers": ans, "split": split,
            "updates": {str(k): v for k, v in updates.items()}, "stmt_text": stmt_text, "upd_text": upd_text,
            "questions": qs, "eval_facts": ev, "eval_upd_facts": sorted(ev_upd),
            "city_ids": [enc(w)[0] for w in W.CITIES], "job_ids": [enc(w)[0] for w in W.JOBS]}
    return meta, seqs


def story_seqs(tok, stories):
    out = []
    for g in ("unrel", "t4"):
        lo, hi = W.STORY_RANGES[g]
        for s in stories[lo:hi]:
            ids = tok(s.replace("\n", " ").strip()).input_ids[:W.STORY_TOKENS]
            if len(ids) >= 16:
                out.append({"group": g, "ids": ids, "a0": -1, "na": 0, "fact": -1, "var": -1})
    return out


def f4d_dir(spec):
    return os.path.join(workspace(spec), "f4d")


def world_dir(spec, scale, seed):
    return os.path.join(f4d_dir(spec), f"n{scale}", f"seed{seed}")


def _save_part(d, seqs, acts_k, acts_f, extra):
    os.makedirs(d, exist_ok=True)
    torch.save(torch.cat(acts_k), os.path.join(d, "H_key.pt"))
    torch.save(torch.cat(acts_f), os.path.join(d, "H_final.pt"))
    np.save(os.path.join(d, "ids.npy"), np.concatenate([np.asarray(s["ids"]) for s in seqs]))
    np.save(os.path.join(d, "off.npy"), np.cumsum([0] + [len(s["ids"]) for s in seqs]))
    for s in seqs:
        s.pop("ids")
    json.dump(dict(extra, seqs=seqs), open(os.path.join(d, "world.json"), "w"))


def build_caches(ctx, scales, seeds):
    spec = ctx.spec
    stories = W.load_stories()
    sd = os.path.join(f4d_dir(spec), "stories")
    if not os.path.exists(os.path.join(sd, "world.json")):
        ss = story_seqs(ctx.tok, stories)
        a = run_acts(ctx.model, [s["ids"] for s in ss], ctx.dev, (spec.key_layer, spec.final_layer), spec.torch_dtype, bs=32)
        _save_part(sd, ss, a[spec.key_layer], a[spec.final_layer], {})
        log("stories cache built")
    excl = None
    for sc in scales:
        for seed in seeds:
            d = world_dir(spec, sc, seed)
            if os.path.exists(os.path.join(d, "world.json")):
                continue
            excl = excl if excl is not None else ktrain_names(spec, ctx.tok)
            meta, seqs = make_world(seed, SCALES[sc], ctx.tok, stories, excl)
            a = run_acts(ctx.model, [s["ids"] for s in seqs], ctx.dev, (spec.key_layer, spec.final_layer), spec.torch_dtype)
            _save_part(d, seqs, a[spec.key_layer], a[spec.final_layer], {"meta": meta})
            log(f"world n{sc} seed{seed} built: {len(seqs)} seqs")


class Cache:
    """World part + shared story part, concatenated; same interface as cache.Cache."""

    def __init__(self, spec, scale, seed):
        self.spec = spec
        parts = [world_dir(spec, scale, seed), os.path.join(f4d_dir(spec), "stories")]
        Hk, Hf, ids, offs, self.seqs = [], [], [], [], []
        base = 0
        for i, d in enumerate(parts):
            w = json.load(open(os.path.join(d, "world.json")))
            if i == 0:
                self.meta = w["meta"]
            self.seqs += w["seqs"]
            Hk.append(torch.load(os.path.join(d, "H_key.pt"), map_location="cpu", weights_only=True))
            Hf.append(torch.load(os.path.join(d, "H_final.pt"), map_location="cpu", weights_only=True))
            ids.append(np.load(os.path.join(d, "ids.npy")))
            o = np.load(os.path.join(d, "off.npy"))
            offs.append(o[:-1] + base if i == 0 else o + base)
            base += int(o[-1])
        self.Hk, self.Hf = torch.cat(Hk), torch.cat(Hf)
        self.ids, self.off = np.concatenate(ids), np.concatenate(offs)
        self.st = np.load(os.path.join(workspace(spec), "whiten.npz"))
        self.groups = {}
        for i, s in enumerate(self.seqs):
            self.groups.setdefault(s["group"], []).append(i)

    pos = _Cache.pos
    hk = _Cache.hk
    hf = _Cache.hf


# ---------------------------------------------------------------- world dict for the arms
def load_world(ctx, scale, seed):
    c = Cache(ctx.spec, scale, seed)
    m = c.meta
    nf, npp = m["nf"], m["n_people"]
    upd = {int(k): v for k, v in m["updates"].items()}
    stmt = [m["stmt_text"][str(f)] for f in range(nf)]
    updt = {int(k): v for k, v in m["upd_text"].items()}
    ev, ev_upd = m["eval_facts"], m["eval_upd_facts"]
    qs = m["questions"]
    ansf = lambda f: m["answers"][W.RELS[f // npp]][f % npp]  # noqa: E731
    Q = {}
    for kind in ("held", "hard"):
        Q[kind] = [{"f": f, "rel": f // npp, "text": qs[str(f)][kind], "ans": ansf(f)} for f in ev]
    Q["upd"] = [{"f": f, "rel": f // npp, "text": qs[str(f)]["held"], "ans": upd[f], "old": ansf(f)} for f in ev_upd]
    Q["untouched"] = [q for q in Q["held"] if q["f"] not in upd]
    stories, n = [], 0
    for i in c.groups["t4"]:
        a, b = int(c.off[i]), int(c.off[i + 1])
        local = np.arange(0, (b - a) - 1)
        take = min(len(local), C.T4_N - n)
        if take <= 0:
            break
        stories.append({"ids": [int(t) for t in c.ids[a:b]], "local": local[:take], "glob": a + local[:take]})
        n += take
    stream, n = [], 0
    for i in c.groups["unrel"]:
        a, b = int(c.off[i]), int(c.off[i + 1])
        npos = (b - 1) - a
        take = min(npos, C.STREAM_N - n)
        stream.append(ctx.tok.decode([int(t) for t in c.ids[a:a + take + 1]], skip_special_tokens=True).strip())
        n += take
        if n >= C.STREAM_N:
            break
    if ctx.smoke:
        for k in Q:
            Q[k] = Q[k][::8]
        stories = stories[:4]
    return {"scale": scale, "seed": seed, "cache": c, "meta": m, "nf": nf, "np": npp, "stmt": stmt, "upd": upd,
            "upd_text": updt, "Q": Q, "stories": stories, "stream": stream, "people": m["people"]}


def build_corpus(world, task, superseded=False):
    """Chronological sentence chunks: (text, fact, is_fact_chunk). t1: statements; t2: + corrections;
    t3: + distractor stream. superseded=True drops the fact sentence of every corrected statement
    (generator labels: the oracle keeps only the latest statement per subject and relation)."""
    out = []
    for f in range(world["nf"]):
        ch = C.chunks_of(world["stmt"][f], "sent")
        for j, x in enumerate(ch):
            last = j == len(ch) - 1
            if superseded and task == "t2" and last and f in world["upd"]:
                continue
            out.append((x, f, last))
    if task == "t2":
        for f in sorted(world["upd"]):
            ch = C.chunks_of(world["upd_text"][f], "sent")
            for j, x in enumerate(ch):
                out.append((x, f + 100_000, j == len(ch) - 1))
    if task == "t3":
        for s in world["stream"]:
            for x in C.chunks_of(s, "sent"):
                out.append((x, -1, False))
    return out


# ---------------------------------------------------------------- sentence encoder
class Embedder:
    def __init__(self, name, dev):
        from transformers import AutoModel, AutoTokenizer
        repo, rev = EMBEDDERS[name]
        self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        self.model = AutoModel.from_pretrained(repo, revision=rev).to(dev).eval()
        self.dev, self.name = dev, name
        self.memo = {}

    @torch.no_grad()
    def __call__(self, texts, query=False, instr=True, bs=128):
        pre = BGE_QUERY_INSTR if (query and instr) else ""
        out = [None] * len(texts)
        todo = [i for i, t in enumerate(texts) if (pre + t) not in self.memo]
        order = sorted(todo, key=lambda i: len(texts[i]))
        for b in range(0, len(order), bs):
            ch = order[b:b + bs]
            x = self.tok([pre + texts[i] for i in ch], padding=True, truncation=True, max_length=128,
                         return_tensors="pt").to(self.dev)
            e = F.normalize(self.model(**x).last_hidden_state[:, 0].float(), dim=-1).cpu()
            for j, i in enumerate(ch):
                self.memo[pre + texts[i]] = e[j]
        for i, t in enumerate(texts):
            out[i] = self.memo[pre + t]
        return torch.stack(out) if out else torch.zeros(0, 1)


class EmbRetr:
    """Cosine top-k over a sentence-chunk corpus. order: chron | best_last."""

    def __init__(self, emb, corpus, instr):
        self.emb, self.corpus, self.instr = emb, corpus, instr
        self.D = emb([c[0] for c in corpus])
        self._bm = None

    def scores(self, qtexts):
        return (self.emb(qtexts, query=True, instr=self.instr) @ self.D.T).numpy()

    def retrieve(self, qtexts, k, order):
        """Returns (ordered chunk texts, {gate statistic: per-query array}, top-k indices).
        Gate statistics: cos = top-1 cosine; margin = top-1 minus top-2 cosine; z = top-1 cosine
        z-scored against the query's cosines over the whole corpus; bm25_per_term = BM25 (b = 1.0)
        top score over the same corpus / number of query terms."""
        S = self.scores(qtexts)
        ctxs, idxs = [], []
        top = {g: [] for g in EMB_GATE_STATS}
        if self._bm is None:
            self._bm = C.BM25([c[0] for c in self.corpus], b=1.0)
        for q, s in zip(qtexts, S):
            o = np.argsort(-s, kind="stable")
            idx = list(o[:k])
            top["cos"].append(float(s[o[0]]))
            top["margin"].append(float(s[o[0]] - s[o[1]]) if len(o) > 1 else float(s[o[0]]))
            top["z"].append(float((s[o[0]] - s.mean()) / (s.std() + 1e-9)))
            b = self._bm.scores(q)
            nt, _ = self._bm.qstats(q)
            top["bm25_per_term"].append(float(b.max() / nt) if b.max() > 0 else -1e9)
            idxs.append(idx)
            ctxs.append([self.corpus[i][0] for i in C.arrange(idx, s, order)])
        return ctxs, {g: np.array(v) for g, v in top.items()}, idxs


class BM25Retr:
    def __init__(self, corpus, b):
        self.corpus = corpus
        self.ix = C.BM25([c[0] for c in corpus], b=b)

    def retrieve(self, qtexts, k, order):
        ctxs, top = [], {g: [] for g in C.GATE_STATS["bm25"]}
        for q in qtexts:
            s = self.ix.scores(q)
            idx = C.topk_from_scores(s, k, positive_only=True)
            t = float(s[idx[0]]) if idx else -1e9
            nt, mx = self.ix.qstats(q)
            top["raw"].append(t)
            top["per_term"].append(t / nt if idx else -1e9)
            top["frac_idf"].append(t / mx if idx else -1e9)
            top["max_idf"].append(self.ix.max_idf_matched(q, idx[0]) if idx else -1e9)
            ctxs.append([self.corpus[i][0] for i in C.arrange(idx, s, order)])
        return ctxs, {g: np.array(v) for g, v in top.items()}


def exact_name_ctx(world, corpus, qs):
    """Name oracle: every chunk containing the asked person's name as a word, chronological."""
    people = set(world["people"])
    by = {}
    for i, (x, _, _) in enumerate(corpus):
        for w in set(re.findall(r"[A-Z][a-z]+", x)) & people:
            by.setdefault(w, []).append(i)
    return [[corpus[i][0] for i in by.get(world["people"][q["f"] % world["np"]], [])] for q in qs]


# ---------------------------------------------------------------- memory (float, settings from `onlineslotdam tune`)
class Slot:
    """slot_float with the tuned settings and calibration, writes as published, plus a live reader that
    applies the same read to positions decoded during generation."""

    def __init__(self, ctx, world, mem_settings):
        spec, cache = ctx.spec, world["cache"]
        self.ctx, self.spec = ctx, spec
        tuning, calib = mem_settings
        key_seeds = sorted(int(k) for k in calib["mu_s"])
        net_seed = key_seeds[world["seed"] % len(key_seeds)]
        self.net = load_keynet(spec, net_seed)
        S0 = project(self.net, cache, spec)
        self.mu_s = calib["mu_s"][str(net_seed)]
        S = center_keys(S0, self.mu_s)
        R0 = F.normalize(cache.Hf.float(), dim=1)
        self.mu_w, self.Wh = whitener(cache.st)
        ck = tuning["chosen"]["float"]
        self.thr_s0 = ck["read"]["thr_s0"]
        self.alpha = ck["read"]["b"] * float(cache.st["final_norm_median"])
        tau_surp = tuning["tau_surp"]
        mem = _mem(spec, calib["mu_r_init"], "float", "float", "delta", calib["bg_raw"][str(net_seed)],
                   ck["read"]["thr_bg"], tau_s_m=ck["match"]["tau_s_m"], tau_r_m=ck["match"]["tau_r_m"],
                   max_slots=MAX_SLOTS)
        head = ctx.head
        upd_pos, stmt_of = [], {}
        for i, s in enumerate(cache.seqs):
            if s["group"] == "stmt":
                stmt_of[s["fact"]] = int(cache.off[i]) + s["a0"] - 1 + np.arange(s["na"])
            elif s["group"] == "upd":
                p = int(cache.off[i]) + s["a0"] - 1
                upd_pos.append((s["fact"], p, int(cache.ids[p + 1])))
        st_pos = np.concatenate([stmt_of[f] for f in range(world["nf"])])
        T_st = head.U[torch.as_tensor(cache.ids[st_pos + 1])]
        t0 = time.time()
        mem.write_batch(S[st_pos], R0[st_pos], S0[st_pos], T_st, st_pos)
        self.write_s = time.time() - t0
        upd_pos.sort()
        m2 = mem.clone()
        up = np.array([p for _, p, _ in upd_pos], dtype=np.int64)
        m2.write_batch(S[up], R0[up], S0[up], head.U[torch.as_tensor([t for _, _, t in upd_pos])], up)
        # T3: the published surprise-gated writes over the 16,000 stream positions
        m3 = mem.clone()
        pos_un = cache.pos("unrel")[:C.STREAM_N]
        base_loss = head.score(cache.hf(pos_un), cache.ids[pos_un + 1], chunk=256)["loss"]
        for ci in np.where(base_loss > tau_surp)[0]:
            p = int(pos_un[ci])
            Y1, fam1, _ = m3.read(S[p:p + 1], R0[p:p + 1], S0[p:p + 1])
            yg1 = gate_vec(Y1, fam1, self.thr_s0) * self.alpha
            le = float(base_loss[ci]) if float(yg1.norm()) == 0.0 else float(
                head.score(cache.hf(np.array([p])), np.array([cache.ids[p + 1]]), yg1, chunk=256)["loss"][0])
            if le > tau_surp:
                m3.write_one(S[p], R0[p], S0[p], head.U[int(cache.ids[p + 1])], p)
        self.mems = {"t1": mem, "t2": m2, "t3": m3}
        pos_t4 = np.concatenate([s["glob"] for s in world["stories"]])
        Y4, f4_, _ = mem.read(S[pos_t4], R0[pos_t4], S0[pos_t4])
        Yg4 = gate_vec(Y4, f4_, self.thr_s0) * self.alpha
        op = (Yg4.norm(dim=1) > 0).numpy()
        Hb = cache.hf(pos_t4)
        kl, chg = C.kl_rows(ctx, Hb[op], Hb[op] + Yg4[op]) if op.any() else (0.0, 0)
        self.t4 = {"mean_kl": kl / C.T4_N, "top1_changed": chg / C.T4_N, "gate_open": float(op.mean())}
        self.info = {"slots": int(mem.m), "slots_t2": int(m2.m), "slots_t3": int(m3.m), "bg_skips": int(mem.bg_skips),
                     "write_s_t1": self.write_s, "max_slots": MAX_SLOTS, "key_seed": net_seed}
        self._S, self._R0, self._S0 = S, R0, S0   # for the live-reader consistency check

    @torch.no_grad()
    def keys_live(self, Hk, mask, hf_last):
        """Hk (B,T,D) key-layer residuals of the decoded prefix (left-padded), mask (B,T), hf_last (B,D)."""
        X = (Hk.float().cpu() - self.mu_w) @ self.Wh
        s0 = F.normalize(self.net(X, mask.float().cpu())[:, -1], dim=-1)
        S0 = F.normalize(s0, dim=1)
        S = center_keys(S0, self.mu_s)
        R0 = F.normalize(hf_last.float().cpu(), dim=1)
        return S, R0, S0

    @torch.no_grad()
    def read(self, task, Hk, mask, hf_last):
        S, R0, S0 = self.keys_live(Hk, mask, hf_last)
        Y, fam, _ = self.mems[task].read(S, R0, S0)
        return gate_vec(Y, fam, self.thr_s0) * self.alpha


# ---------------------------------------------------------------- generation (one path for every arm)
@torch.no_grad()
def generate(ctx, prompts, max_new=MAX_NEW, bs=64, slot=None, task="t1", slot_steps=None):
    """Greedy decoding of up to max_new tokens. prompts: list of token-id lists.
    slot_steps: None = memory read at every decoded position (published rule); 1 = first position only.
    Returns (list of generated id lists, array of first-step argmax ids)."""
    from transformers import DynamicCache
    model, dev = ctx.model, ctx.dev
    pad = ctx.tok.pad_token_id if ctx.tok.pad_token_id is not None else ctx.tok.eos_token_id
    gens, first = [None] * len(prompts), np.zeros(len(prompts), dtype=np.int64)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    kl_, fl_ = ctx.spec.key_layer, ctx.final
    for b0 in range(0, len(order), bs):
        ch = order[b0:b0 + bs]
        T = max(len(prompts[i]) for i in ch)
        inp = torch.full((len(ch), T), pad, dtype=torch.long)
        am = torch.zeros(len(ch), T, dtype=torch.long)
        for r, i in enumerate(ch):
            inp[r, T - len(prompts[i]):] = torch.tensor(prompts[i])
            am[r, T - len(prompts[i]):] = 1
        posi = (am.cumsum(-1) - 1).clamp(min=0)
        pk = DynamicCache()
        cur = {}
        hooks = [model.model.layers[fl_].register_forward_hook(
            lambda m, i, o: cur.__setitem__("f", o[0] if isinstance(o, tuple) else o))]
        if slot is not None:
            hooks.append(model.model.layers[kl_].register_forward_hook(
                lambda m, i, o: cur.__setitem__("k", o[0] if isinstance(o, tuple) else o)))
        out = torch.zeros(len(ch), max_new, dtype=torch.long)
        hk_buf, am_full, x, px = None, am, inp, posi
        try:
            for step in range(max_new):
                model.model(input_ids=x.to(dev), attention_mask=am_full.to(dev), position_ids=px.to(dev),
                            past_key_values=pk, use_cache=True)
                hf = cur["f"][:, -1].float()
                if slot is not None and (slot_steps is None or step < slot_steps):
                    k = cur["k"].float().cpu()
                    hk_buf = k if hk_buf is None else torch.cat([hk_buf, k], 1)
                    hf = hf + slot.read(task, hk_buf, am_full, hf).to(hf.device)
                lg = ctx.head.logits(hf)
                nxt = lg.argmax(-1).cpu()
                if step == 0:
                    first[ch] = nxt.numpy()
                out[:, step] = nxt
                x = nxt[:, None]
                am_full = torch.cat([am_full, torch.ones(len(ch), 1, dtype=torch.long)], 1)
                px = px[:, -1:] + 1
        finally:
            for h in hooks:
                h.remove()
        for r, i in enumerate(ch):
            gens[i] = out[r].tolist()
    return gens, first


def norm_text(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def em(gen_text, ans):
    g, a = norm_text(gen_text), norm_text(ans)
    return bool(a) and (g == a or g.startswith(a + " "))


def prompt_ids(ctx, qtext, lines):
    pre = ctx.bos + (ctx.enc("\n".join(lines)) + ctx.nl if lines else [])
    return pre + ctx.enc(qtext), len(pre) - len(ctx.bos)


def run_arm(ctx, qs, ctx_lines, slot=None, task="t1", targets=("ans",), slot_steps=None):
    """Score one arm on one probe. Returns dict of per-query correctness arrays (gen EM and first token)."""
    P, ntok = zip(*[prompt_ids(ctx, q["text"], ctx_lines[j]) for j, q in enumerate(qs)]) if qs else ((), ())
    gens, first = generate(ctx, list(P), slot=slot, task=task, slot_steps=slot_steps)
    texts = [ctx.tok.decode(g, skip_special_tokens=True) for g in gens]
    out = {"ntok": np.array(ntok, dtype=float), "text": texts}
    for t in targets:
        out[t] = np.array([em(x, q[t]) for x, q in zip(texts, qs)])
        # lenient secondary: continuation starts with the answer string, word boundary not required
        out[t + "_prefix"] = np.array([norm_text(x).startswith(norm_text(q[t])) for x, q in zip(texts, qs)])
        # lenient secondary: the answer occurs as whole words anywhere in the 8 generated tokens
        out[t + "_contains"] = np.array([f" {norm_text(q[t])} " in f" {norm_text(x)} " for x, q in zip(texts, qs)])
        out[t + "_first"] = np.array([int(fi) == ctx.enc(q[t])[0] for fi, q in zip(first, qs)])
    return out


# ---------------------------------------------------------------- tune (seed 200, 1k)
def rel_mean(qs, v):
    by = {}
    for q, x in zip(qs, v):
        by.setdefault(q["rel"], []).append(float(x))
    return float(np.mean([np.mean(a) for a in by.values()])) if by else float("nan")


def fact_hits(corpus, qs, S, k):
    fi = {c[1]: i for i, c in enumerate(corpus) if c[2] and 0 <= c[1] < 100_000}
    out = []
    for q, s in zip(qs, S):
        idx = np.argsort(-s, kind="stable")[:k]
        out.append(fi[q["f"]] in set(idx.tolist()))
    return float(np.mean(out))


def gate_sweep(arm_c, base_c, top, stop, kls):
    cands = np.unique(np.concatenate([[-1e9], top, stop, [1e9]]))
    rows = []
    for thr in cands:
        t1 = float(np.where(top >= thr, arm_c, base_c).mean())
        kl = float(kls[stop >= thr].sum() / C.T4_N)
        rows.append((float(thr), t1, kl))
    ok = [x for x in rows if x[2] <= C.DAMAGE_BUDGET]
    thr, t1g, klg = max(ok, key=lambda x: (x[1], -x[2], -x[0]))
    return {"thr": thr, "t1_gated": t1g, "t4_kl_gated": klg, "query_pass_rate": float((top >= thr).mean()),
            "story_open_rate": float((stop >= thr).mean()), "t1_ungated": float(arm_c.mean()),
            "t4_kl_ungated": float(kls.sum() / C.T4_N)}


def gate_sweep2(c_h, b_h, top_h, c_d, b_d, top_d, stop, kls):
    """Objective = mean of gated held and gated hard recall, subject to T4 KL <= 0.003."""
    cands = np.unique(np.concatenate([[-1e9], top_h, top_d, stop, [1e9]]))
    rows = []
    for thr in cands:
        h = float(np.where(top_h >= thr, c_h, b_h).mean())
        d = float(np.where(top_d >= thr, c_d, b_d).mean())
        kl = float(kls[stop >= thr].sum() / C.T4_N)
        rows.append((float(thr), (h + d) / 2, h, d, kl))
    ok = [x for x in rows if x[4] <= C.DAMAGE_BUDGET]
    thr, obj, h, d, kl = max(ok, key=lambda x: (x[1], -x[4], -x[0]))
    return {"thr": thr, "objective": obj, "t1_gated": h, "t1_hard_gated": d, "t4_kl_gated": kl,
            "query_pass_rate": float((top_h >= thr).mean()), "hard_pass_rate": float((top_d >= thr).mean()),
            "story_open_rate": float((stop >= thr).mean()), "t1_ungated": float(c_h.mean()),
            "t1_hard_ungated": float(c_d.mean()), "t4_kl_ungated": float(kls.sum() / C.T4_N)}


def with_note(ctxs):
    return [[RECENCY_NOTE] + c for c in ctxs]


def tune(ctx, run, out_dir, mem_settings):
    w = load_world(ctx, TUNE_SCALE, VAL_SEED)
    Qh, Qd = w["Q"]["held"], w["Q"]["hard"]
    qh, qd = [q["text"] for q in Qh], [q["text"] for q in Qd]
    corp = build_corpus(w, "t1")
    out = {"scale": TUNE_SCALE, "val_seed": VAL_SEED, "n_held": len(Qh), "hard_template_overlap": check_hard_templates()}
    # 1. retrieval-only grid
    grid, embs = [], {}
    for name in EMBEDDERS:
        embs[name] = Embedder(name, ctx.dev)
        for instr in (True, False):
            r = EmbRetr(embs[name], corp, instr)
            Sh, Sd = r.scores(qh), r.scores(qd)
            row = {"embedder": name, "instr": instr}
            for k in KS:
                row[f"held_hit{k}"] = fact_hits(corp, Qh, Sh, k)
                row[f"hard_hit{k}"] = fact_hits(corp, Qd, Sd, k)
            row["score"] = (row["held_hit3"] + row["hard_hit3"]) / 2
            grid.append(row)
            log("grid", row)
    best = max(grid, key=lambda r: r["score"])
    small = [r for r in grid if r["embedder"] == "bge-small" and r["score"] >= best["score"] - 0.005]
    pick = max(small, key=lambda r: r["score"]) if small else best
    out["grid"], out["embedder"], out["instr"] = grid, pick["embedder"], pick["instr"]
    emb = embs[pick["embedder"]]
    for n in list(embs):
        if n != pick["embedder"]:
            del embs[n]
    log("embedder pick", pick)
    bm = BM25Retr(corp, BM25_REF["b"])
    out["bm25_hits"] = {kind: fact_hits(corp, qs, [bm.ix.scores(x) for x in [q["text"] for q in qs]], 3)
                        for kind, qs in (("held", Qh), ("hard", Qd))}
    # 2. memory: live-reader consistency on statement prompts (keys at the answer position vs cached)
    slot = Slot(ctx, w, mem_settings)
    cache = w["cache"]
    J = [i for i, s in enumerate(cache.seqs) if s["group"] == "stmt"][:: max(1, w["nf"] // 96)]
    prompts = [[int(t) for t in cache.ids[int(cache.off[i]):int(cache.off[i]) + cache.seqs[i]["a0"]]] for i in J]
    captured = []
    orig = slot.read

    def spy(task, Hk, mask, hf):
        captured.append(slot.keys_live(Hk, mask, hf))
        return orig(task, Hk, mask, hf)
    slot.read = spy
    gens, first = generate(ctx, prompts, max_new=1, bs=len(prompts), slot=slot)
    slot.read = orig
    S_l, R_l, _ = captured[0]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # generate's internal order
    cos_s, cos_r, ok = [], [], []
    for r_, i in enumerate(order):
        si = J[i]
        p = int(cache.off[si]) + cache.seqs[si]["a0"] - 1
        cos_s.append(float(S_l[r_] @ slot._S[p]))
        cos_r.append(float(R_l[r_] @ slot._R0[p]))
        ok.append(int(first[i]) == int(cache.ids[p + 1]))
    out["live_reader_check"] = {"n": len(J), "subject_key_cos_min": min(cos_s), "subject_key_cos_mean": float(np.mean(cos_s)),
                                "rel_key_cos_min": min(cos_r), "rel_key_cos_mean": float(np.mean(cos_r)),
                                "ident_first_token": float(np.mean(ok)), "slot_info": slot.info, "slot_t4": slot.t4}
    log("live reader", out["live_reader_check"])
    # 3. base and memory on the tuning questions (context only; nothing is tuned on the memory)
    base = {k: run_arm(ctx, qs, [[] for _ in qs]) for k, qs in (("held", Qh), ("hard", Qd))}
    sl = {k: run_arm(ctx, qs, [[] for _ in qs], slot=slot) for k, qs in (("held", Qh), ("hard", Qd))}
    out["base"] = {k: rel_mean(qs, base[k]["ans"]) for k, qs in (("held", Qh), ("hard", Qd))}
    out["slot_float"] = {k: rel_mean(qs, sl[k]["ans"]) for k, qs in (("held", Qh), ("hard", Qd))}
    log("base", out["base"], "slot", out["slot_float"])
    # 4. emb_k: k and order, LM in the loop (mean of held and hard generated EM)
    er = EmbRetr(emb, corp, out["instr"])
    ksel = []
    for k in KS:
        for order in (ORDERS if k > 1 else ("chron",)):
            res = {}
            for kind, qs, qt in (("held", Qh, qh), ("hard", Qd, qd)):
                cx, _, _ = er.retrieve(qt, k, order)
                res[kind] = rel_mean(qs, run_arm(ctx, qs, cx)["ans"])
            ksel.append({"k": k, "order": order, **res, "score": (res["held"] + res["hard"]) / 2})
            log("emb_k", ksel[-1])
    kb = max(ksel, key=lambda r: r["score"])
    out["emb_k_grid"], out["k"], out["order"] = ksel, kb["k"], kb["order"]
    # emb_recency needs at least two retrieved statements for its rule to act: own k in {3, 5}
    rsel = []
    for k in KS_RECENCY:
        res = {}
        for kind, qs, qt in (("held", Qh, qh), ("hard", Qd, qd)):
            cx, _, _ = er.retrieve(qt, k, "chron")
            res[kind] = rel_mean(qs, run_arm(ctx, qs, with_note(cx))["ans"])
        rsel.append({"k": k, **res, "score": (res["held"] + res["hard"]) / 2})
        log("emb_recency", rsel[-1])
    out["emb_recency_grid"], out["k_recency"] = rsel, max(rsel, key=lambda r: r["score"])["k"]
    # 5. gates at matched damage
    out["gates"] = tune_gates(ctx, run, w, er, bm, base["held"]["ans"], out, base_hard=base["hard"]["ans"])
    run.memo.clear()
    json.dump(out, open(os.path.join(out_dir, "tune_f4d.json"), "w"), indent=1, default=float)
    return out


def tune_gates(ctx, run, w, er, bm, base_c, out, base_hard=None):
    """Gates at matched damage (T4 KL <= 0.003). The embedding arms choose their gate statistic from
    EMB_GATE_STATS and maximise the mean of gated held and gated hard-paraphrase recall (generated EM,
    seed 200); BM25 keeps the first-token harness objective (held only)."""
    Qh, Qd = w["Q"]["held"], w["Q"]["hard"]
    qh, qd = [q["text"] for q in Qh], [q["text"] for q in Qd]
    if base_hard is None:
        base_hard = run_arm(ctx, Qd, [[] for _ in Qd])["ans"]
    st = w["stories"]
    sq = C.story_qtexts(ctx, st)
    base_story_R = run.resid(C.story_items(ctx, st, [[] for _ in st]), bs=16)
    gates = {}
    for arm, order, note, k in (("emb_k", out["order"], False, out["k"]),
                                ("emb_recency", "chron", True, out["k_recency"])):
        cx, topd, _ = er.retrieve(qh, k, order)
        c_h = run_arm(ctx, Qh, with_note(cx) if note else cx)["ans"]
        cx, topdd, _ = er.retrieve(qd, k, order)
        c_d = run_arm(ctx, Qd, with_note(cx) if note else cx)["ans"]
        sc, stopd, _ = er.retrieve(sq, k, order)
        sc = with_note(sc) if note else sc
        kls, _ = C.t4_prompt(ctx, run, w, sc, base_story_R)
        per = {g: gate_sweep2(c_h, base_c, topd[g], c_d, base_hard, topdd[g], stopd[g], kls) for g in EMB_GATE_STATS}
        g = max(per, key=lambda x: per[x]["objective"])
        gates[arm] = dict(per[g], stat=g, by_stat=per)
        log("gate", arm, g, per[g])
    gates["emb_supersede_oracle"] = dict(gates["emb_k"], note="same retriever and T1 corpus as emb_k; same rule")
    cx, topd = bm.retrieve(qh, 3, BM25_REF["order"])
    arm_c = run_arm(ctx, Qh, cx)["ans"]
    sc, stopd = bm.retrieve(sq, 3, BM25_REF["order"])
    kls, _ = C.t4_prompt(ctx, run, w, sc, base_story_R)
    per = {g: gate_sweep(arm_c, base_c, topd[g], stopd[g], kls) for g in C.GATE_STATS["bm25"]}
    g = max(per, key=lambda x: per[x]["t1_gated"])
    gates["bm25_k3"] = dict(per[g], stat=g, by_stat=per)
    log("gate bm25_k3", g, per[g])
    run.memo.clear()
    return gates


# ---------------------------------------------------------------- eval one (scale, seed)
def latency(ctx, qs, fn, slot=None):
    ms = []
    for q in qs[:LAT_N]:
        with C.Timer(ctx.dev) as tm:
            lines = fn(q)
            P, _ = prompt_ids(ctx, q["text"], lines)
            generate(ctx, [P], max_new=1, bs=1, slot=slot)
        ms.append(tm.ms)
    return float(np.median(ms))


def eval_one(ctx, run, scale, seed, tc, mem_settings, out_dir):
    t_start = time.time()
    run.memo.clear()
    w = load_world(ctx, scale, seed)
    Q = w["Q"]
    probes = {"held": ("t1", Q["held"]), "hard": ("t1", Q["hard"]), "upd": ("t2", Q["upd"]),
              "untouched": ("t2", Q["untouched"]), "t3": ("t3", Q["held"])}
    tgt = lambda p: ("ans", "old") if p == "upd" else ("ans",)  # noqa: E731
    corp = {t: build_corpus(w, t) for t in ("t1", "t2", "t3")}
    corp_sup = build_corpus(w, "t2", superseded=True)
    emb = Embedder(tc["embedder"], ctx.dev)
    k, order, instr, kr = tc["k"], tc["order"], tc["instr"], tc["k_recency"]
    G = tc["gates"]
    R = {}      # R[arm][probe] = run_arm output (+ "pass" for gated)
    extra = {"n_queries": {p: len(qs) for p, (_, qs) in probes.items()}}

    def go(arm, ctxs_fn, slot=None, slot_steps=None, only=None):
        R[arm] = {}
        for p, (task, qs) in probes.items():
            if only and p not in only:
                continue
            cx, top = ctxs_fn(p, task, qs)
            R[arm][p] = run_arm(ctx, qs, cx, slot=slot, task=task, targets=tgt(p), slot_steps=slot_steps)
            if top is not None:
                R[arm][p]["top"] = top
        log(f"n{scale} s{seed} {arm} done ({time.time() - t_start:.0f}s)")

    go("base", lambda p, t, qs: ([[] for _ in qs], None))
    go("exact_name", lambda p, t, qs: (exact_name_ctx(w, corp[t], qs), None))
    bms = {t: BM25Retr(corp[t], BM25_REF["b"]) for t in corp}
    gs = G["bm25_k3"]["stat"]

    def bm_fn(p, t, qs):
        cx, topd = bms[t].retrieve([q["text"] for q in qs], 3, BM25_REF["order"])
        return cx, topd[gs]
    go("bm25_k3", bm_fn)
    ers = {t: EmbRetr(emb, corp[t], instr) for t in corp}
    er_sup = EmbRetr(emb, corp_sup, instr)

    def emb_fn(retr, ordr, note, kk):
        def f(p, t, qs):
            cx, top, _ = retr(t).retrieve([q["text"] for q in qs], kk, ordr)
            return (with_note(cx) if note else cx), top
        return f
    go("emb_k", emb_fn(lambda t: ers[t], order, False, k))
    # supersede oracle: differs from emb_k only on the T2 corpus
    R["emb_supersede_oracle"] = {p: R["emb_k"][p] for p in ("held", "hard", "t3")}
    for p in ("upd", "untouched"):
        task, qs = probes[p]
        cx, top, _ = er_sup.retrieve([q["text"] for q in qs], k, order)
        R["emb_supersede_oracle"][p] = dict(run_arm(ctx, qs, cx, task=task, targets=tgt(p)), top=top)
    log(f"n{scale} s{seed} emb_supersede_oracle done ({time.time() - t_start:.0f}s)")
    go("emb_recency", emb_fn(lambda t: ers[t], "chron", True, kr))
    t0 = time.time()
    slot = Slot(ctx, w, mem_settings)
    extra["slot_build_s"] = time.time() - t0
    extra["slot_info"] = slot.info
    go("slot_float", lambda p, t, qs: ([[] for _ in qs], None), slot=slot)
    # exploratory (cannot change the verdict): memory read at the first decoded position only
    go("slot_float_readonce", lambda p, t, qs: ([[] for _ in qs], None), slot=slot, slot_steps=1,
       only=("held", "hard", "upd", "untouched"))
    for arm in ("bm25_k3", "emb_k", "emb_supersede_oracle", "emb_recency"):
        thr = G[arm]["thr"]
        R[arm + "_gated"] = {}
        for p in probes:
            a, b = R[arm][p], R["base"][p]
            ps = (a["top"][G[arm]["stat"]] if isinstance(a["top"], dict) else a["top"]) >= thr
            d = {"pass": ps, "ntok": np.where(ps, a["ntok"], 0.0)}
            for key in a:
                if key in ("ntok", "text", "top"):
                    continue
                d[key] = np.where(ps, a[key], b[key])
            R[arm + "_gated"][p] = d
    # T4
    st = w["stories"]
    sq = C.story_qtexts(ctx, st)
    base_story_R = run.resid(C.story_items(ctx, st, [[] for _ in st]), bs=16)
    t4 = {"base": {"mean_kl": 0.0}, "exact_name": {"mean_kl": 0.0, "note": "no person name occurs in T4 stories"},
          "slot_float": slot.t4}
    sc, stopd = bms["t1"].retrieve(sq, 3, BM25_REF["order"])
    kls, chg = C.t4_prompt(ctx, run, w, sc, base_story_R)
    t4["bm25_k3"] = C.t4_summary(kls, chg, np.ones(len(st), dtype=bool))
    t4["bm25_k3_gated"] = C.t4_summary(kls, chg, stopd[gs] >= G["bm25_k3"]["thr"])
    for arm, ordr, note, kk in (("emb_k", order, False, k), ("emb_recency", "chron", True, kr)):
        sc, stopd, _ = ers["t1"].retrieve(sq, kk, ordr)
        sc = with_note(sc) if note else sc
        kls, chg = C.t4_prompt(ctx, run, w, sc, base_story_R)
        t4[arm] = C.t4_summary(kls, chg, np.ones(len(st), dtype=bool))
        t4[arm + "_gated"] = C.t4_summary(kls, chg, stopd[G[arm]["stat"]] >= G[arm]["thr"])
    t4["emb_supersede_oracle"], t4["emb_supersede_oracle_gated"] = t4["emb_k"], t4["emb_k_gated"]
    extra["exact_name_t4_story_hits"] = int(sum(any(n in ctx.tok.decode(s["ids"]) for n in w["people"]) for s in st))
    # cost (bs = 1, held questions, retrieval + one forward)
    qs = Q["held"]
    cost = {"base": latency(ctx, qs, lambda q: []),
            "exact_name": latency(ctx, qs, lambda q: exact_name_ctx(w, corp["t1"], [q])[0]),
            "bm25_k3": latency(ctx, qs, lambda q: bms["t1"].retrieve([q["text"]], 3, BM25_REF["order"])[0][0]),
            "emb_k": latency(ctx, qs, lambda q: ers["t1"].retrieve([q["text"]], k, order)[0][0]),
            "emb_recency": latency(ctx, qs, lambda q: with_note(ers["t1"].retrieve([q["text"]], kr, "chron")[0])[0]),
            "slot_float": latency(ctx, qs, lambda q: [], slot=slot)}
    cost["emb_supersede_oracle"] = cost["emb_k"]
    arms = {}
    for arm, pr in R.items():
        m = {}
        for p, (task, qsp) in probes.items():
            if p not in pr:
                continue
            d = pr[p]
            if p == "upd":
                m["t2_new"], m["t2_old"] = rel_mean(qsp, d["ans"]), rel_mean(qsp, d["old"])
                m["t2_new_first"], m["t2_old_first"] = rel_mean(qsp, d["ans_first"]), rel_mean(qsp, d["old_first"])
                m["t2_new_contains"], m["t2_old_contains"] = rel_mean(qsp, d["ans_contains"]), rel_mean(qsp, d["old_contains"])
            else:
                key = {"held": "t1_held", "hard": "t1_hard", "untouched": "t2_untouched", "t3": "t3"}[p]
                m[key] = rel_mean(qsp, d["ans"])
                m[key + "_first"] = rel_mean(qsp, d["ans_first"])
                m[key + "_prefix"] = rel_mean(qsp, d["ans_prefix"])
                m[key + "_contains"] = rel_mean(qsp, d["ans_contains"])
                for sfx, kk in (("_by_rel", "ans"), ("_first_by_rel", "ans_first"), ("_contains_by_rel", "ans_contains")):
                    m[key + sfx] = {W.RELS[r]: float(np.mean([x for q, x in zip(qsp, d[kk]) if q["rel"] == r]))
                                    for r in sorted({q["rel"] for q in qsp})}
            if "pass" in d:
                m[f"gate_pass_{p}"] = float(d["pass"].mean())
        m["added_tokens"] = float(pr["held"]["ntok"].mean())
        base_arm = arm.replace("_gated", "").replace("_readonce", "")
        m["t4"] = t4.get(arm.replace("_readonce", ""))
        m["ms"] = cost.get(base_arm)
        m["per_query"] = {p: {kk: np.asarray(v).astype(int).tolist() for kk, v in pr[p].items()
                              if kk in ("ans", "old", "ans_first", "old_first", "ans_prefix", "ans_contains", "old_contains", "pass")}
                          for p in probes if p in pr}
        arms[arm] = m
    samples = {p: [{"q": probes[p][1][j]["text"], "ans": probes[p][1][j]["ans"],
                    **{a: R[a][p]["text"][j] for a in R if p in R[a] and "text" in R[a][p]}} for j in range(min(5, len(probes[p][1])))]
               for p in probes}
    out = {"model": ctx.tag, "scale": scale, "seed": seed, "nf": w["nf"], "device": str(ctx.dev),
           "arms": arms, "extra": extra, "samples": samples, "secs": time.time() - t_start}
    json.dump(out, open(os.path.join(out_dir, f"eval_n{scale}_s{seed}.json"), "w"), default=float)
    log(f"n{scale} s{seed} saved ({out['secs']:.0f}s): " + " | ".join(
        f"{a} held={arms[a]['t1_held']:.3f} hard={arms[a]['t1_hard']:.3f} new={arms[a]['t2_new']:.3f}" for a in
        ("base", "bm25_k3_gated", "emb_k_gated", "emb_supersede_oracle_gated", "emb_recency_gated", "slot_float")))
    return out


# ---------------------------------------------------------------- aggregation and the pre-registered decision rule
PRIMARY_SCALES = ("1k", "5k")
SUM_METRICS = ("t2_new", "t1_hard")
SUM_ARMS = ("base", "exact_name", "bm25_k3", "bm25_k3_gated", "emb_k", "emb_k_gated", "emb_supersede_oracle",
            "emb_supersede_oracle_gated", "emb_recency", "emb_recency_gated", "slot_float", "slot_float_readonce")
COLS = ("t1_held", "t1_hard", "t2_new", "t2_old", "t2_untouched", "t3")
SEC = ("t1_held_first", "t1_hard_first", "t2_new_first", "t1_held_contains", "t1_hard_contains", "t2_new_contains",
       "t1_held_prefix", "t1_hard_prefix")


def _ttest(d):
    from scipy import stats
    d = np.asarray(d, float)
    if len(d) < 2:
        return {"t": float("nan"), "p": float("nan")}
    if np.allclose(d.std(ddof=1), 0):
        return {"t": float("inf") if d.mean() > 0 else float("-inf"), "p": 0.0 if d.mean() > 0 else 1.0}
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return {"t": float(t), "p": float(stats.t.sf(t, len(d) - 1))}


def holm(ps):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(ps)
    order = np.argsort(ps)
    adj, run = np.empty(m), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def verdict(da, db, pa, pb):
    """da, db: mean differences in points (slots - comparator); pa, pb: Holm-adjusted p.
    WIN = one metric >= +5 points with Holm p < 0.05 and the other no worse than -5; LOSS = either
    metric <= -5; NULL = both within +-2; otherwise INCONCLUSIVE."""
    if (da >= 5 and pa < 0.05 and db >= -5) or (db >= 5 and pb < 0.05 and da >= -5):
        return "WIN"
    if da <= -5 or db <= -5:
        return "LOSS"
    if abs(da) <= 2 and abs(db) <= 2:
        return "NULL"
    return "INCONCLUSIVE"


def summary(out_dir, scales=tuple(SCALES), seeds=EVAL_SEEDS):
    """Primary contrasts (1k and 5k): slot_float - emb_supersede_oracle_gated on t2_new and t1_hard,
    one-sided paired t-test over seeds, Holm-corrected across the four contrasts. Secondary (not in
    the Holm family): the same contrasts against emb_recency_gated."""
    E, missing = {}, []
    for sc in scales:
        for s in seeds:
            fn = os.path.join(out_dir, f"eval_n{sc}_s{s}.json")
            if os.path.exists(fn):
                E[(sc, s)] = json.load(open(fn))
            else:
                missing.append(f"n{sc}_s{s}")

    def val(e, arm, key):
        if key == "t4":
            return e["arms"][arm]["t4"]["mean_kl"]
        if arm not in e["arms"]:
            return None
        return e["arms"][arm].get(key)

    out, lines, fam = {"missing": missing, "scales": {}}, [], []
    for sc in scales:
        ss = [s for s in seeds if (sc, s) in E]
        if not ss:
            continue
        S = {"seeds": ss, "nf": E[(sc, ss[0])]["nf"], "means": {}, "sd": {}}
        for a in SUM_ARMS:
            S["means"][a] = {}
            for k in COLS + SEC + ("t4", "added_tokens", "ms"):
                v = [x for x in (val(E[(sc, s)], a, k) for s in ss) if x is not None]
                if v:
                    mult = 1 if k in ("t4", "added_tokens", "ms") else 100
                    S["means"][a][k] = float(np.mean(v)) * mult
                    S["sd"].setdefault(a, {})[k] = float(np.std(v, ddof=1)) * mult if len(v) > 1 else 0.0
        S["by_rel"] = {}
        for a in SUM_ARMS:
            for key in ("t1_held", "t1_hard"):
                for sfx in ("_by_rel", "_first_by_rel", "_contains_by_rel"):
                    vs = [v for v in (E[(sc, s)]["arms"].get(a, {}).get(key + sfx) for s in ss) if v]
                    if vs:
                        S["by_rel"].setdefault(a, {})[key + sfx] = {r: 100 * float(np.mean([v[r] for v in vs])) for r in vs[0]}
        S["slot_info"] = [E[(sc, s)]["extra"]["slot_info"] for s in ss]
        S["contrasts"] = {}
        for comp in ("emb_supersede_oracle_gated", "emb_recency_gated", "emb_supersede_oracle", "emb_recency",
                     "emb_k_gated", "bm25_k3_gated", "exact_name"):
            S["contrasts"][comp] = {}
            for m in SUM_METRICS + ("t1_held", "t3", "t2_old"):
                d = [100 * (val(E[(sc, s)], "slot_float", m) - val(E[(sc, s)], comp, m)) for s in ss]
                S["contrasts"][comp][m] = {"mean": float(np.mean(d)), "per_seed": d, **_ttest(d)}
                if comp == "emb_supersede_oracle_gated" and m in SUM_METRICS and sc in PRIMARY_SCALES:
                    fam.append((sc, m, S["contrasts"][comp][m]["p"]))
        out["scales"][sc] = S
    if fam:
        for (sc, m, _), pa in zip(fam, holm([p for _, _, p in fam])):
            out["scales"][sc]["contrasts"]["emb_supersede_oracle_gated"][m]["p_holm"] = pa
    for sc in PRIMARY_SCALES:
        if sc not in out["scales"]:
            continue
        S = out["scales"][sc]
        for comp in ("emb_supersede_oracle_gated", "emb_recency_gated"):
            c = S["contrasts"][comp]
            pa = c["t2_new"].get("p_holm", c["t2_new"]["p"])
            pb = c["t1_hard"].get("p_holm", c["t1_hard"]["p"])
            S.setdefault("verdict", {})[comp] = verdict(c["t2_new"]["mean"], c["t1_hard"]["mean"], pa, pb)
        S["matched_damage"] = {a: S["means"][a]["t4"] for a in ("slot_float", "emb_supersede_oracle_gated",
                                                                   "emb_recency_gated", "bm25_k3_gated")}
        S["matched_damage_ok"] = all(v <= 0.003 for v in S["matched_damage"].values())
        S["matched_damage_primary_ok"] = all(S["matched_damage"][a] <= 0.003 for a in
                                             ("slot_float", "emb_supersede_oracle_gated", "emb_recency_gated"))
    for sc, S in out["scales"].items():
        lines.append(f"\n### Scale {sc} ({S['nf']} facts; seeds {S['seeds']})\n")
        lines.append("| Arm | T1 held | T1 hard | T2 new / old / unt | T3 | T4 KL | +tokens | ms/q | held 1st-tok | hard 1st-tok |")
        lines.append("|---|---:|---:|:-:|---:|---:|---:|---:|---:|---:|")
        for a in SUM_ARMS:
            m = {k: S["means"][a].get(k, float("nan")) for k in COLS + SEC + ("t4", "added_tokens", "ms")}
            lines.append(f"| `{a}` | {m['t1_held']:.1f} | {m['t1_hard']:.1f} | {m['t2_new']:.1f} / {m['t2_old']:.1f} / "
                         f"{m['t2_untouched']:.1f} | {m['t3']:.1f} | {m['t4']:.4f} | {m['added_tokens']:.0f} | "
                         f"{m['ms']:.0f} | {m['t1_held_first']:.1f} | {m['t1_hard_first']:.1f} |")
        for comp, c in S["contrasts"].items():
            lines.append(f"- slot − `{comp}`: " + "; ".join(
                f"{m} {v['mean']:+.1f} (p={v['p']:.3g}" + (f", Holm {v['p_holm']:.3g}" if "p_holm" in v else "") + ")"
                for m, v in c.items()))
        if "verdict" in S:
            lines.append(f"- **Verdict** vs oracle: **{S['verdict']['emb_supersede_oracle_gated']}**; vs recency "
                         f"(secondary): **{S['verdict']['emb_recency_gated']}**; contrast arms within KL 0.003: "
                         f"{S['matched_damage_primary_ok']}; all gated arms incl. BM25 reference: {S['matched_damage_ok']}")
    out["markdown"] = "\n".join(lines)
    json.dump(out, open(os.path.join(out_dir, "summary_f4d.json"), "w"), indent=1)
    open(os.path.join(out_dir, "summary_f4d.md"), "w").write(out["markdown"] + "\n")
    print(out["markdown"], flush=True)
    log("missing:", missing)
    return out


# ---------------------------------------------------------------- entry point
def run(spec: ModelSpec, stage="all", scales=tuple(SCALES), seeds=EVAL_SEEDS, out_dir="runs/f4d",
        memory_tuning=None, smoke=False):
    """stage: build | tune | eval | summary | all. memory_tuning: the tuning JSON of `onlineslotdam tune`."""
    if spec.has_bos:
        raise SystemExit("the generated-text harness supports models without a BOS token (qwen25-1.5b)")
    os.makedirs(out_dir, exist_ok=True)
    if stage == "summary":
        return summary(out_dir, scales, seeds)
    torch.set_num_threads(4)
    dev = pick_device()
    ctx = C.Ctx(spec, dev, smoke=smoke)
    rn = C.Runner(ctx)
    log(f"f4d {spec.tag} on {dev} stage={stage}")
    mem = C.load_memory_settings(spec, memory_tuning or os.path.join("runs", f"tuning_{spec.tag}.json"))
    if stage in ("build", "tune", "all"):
        build_caches(ctx, [TUNE_SCALE], [VAL_SEED])
    if stage in ("build", "eval", "all"):
        build_caches(ctx, list(scales), list(seeds))
    if stage in ("tune", "all"):
        tune(ctx, rn, out_dir, mem)
    if stage in ("eval", "all"):
        tc = json.load(open(os.path.join(out_dir, "tune_f4d.json")))
        for sc in scales:
            for s in seeds:
                eval_one(ctx, rn, sc, s, tc, mem, out_dir)
    if stage == "all":
        summary(out_dir, scales, seeds)
