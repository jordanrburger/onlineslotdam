"""Outside baselines on exactly the same worlds and queries as the memory.

  Base-ZeroShot              the frozen model with no context
  In-Context (Clean Facts)   all 720 facts as clean sentences in the prompt (~9k tokens), KV-cached
  In-Context (Full Stream)   the raw statement stream with its TinyStories filler (~18k tokens)
  RAG-BM25 (k=1, k=3)        Okapi BM25 over the raw statements, top-k prepended; parser-free
  RAG-BM25-Gated (k=3)       same, retrieval used only above a score threshold tuned on seed 200
  RAG-ExactName              oracle: every statement that contains the queried person's exact name

Scoring is identical to the memory: first answer token, free (whole vocabulary) and constrained.
T2 appends the update statements; T3 adds 16k tokens of unrelated sentences to the retrieval pool
(or, for ExactName, any of them that mention the person); T4 is the KL of next-token predictions on
20k unrelated tokens with the retrieved context prepended.
"""
from __future__ import annotations

from collections import Counter
import copy
import gc
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import world as W
from .models import ModelSpec, load_model_and_tok, pick_device

WORD_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he", "her", "his",
    "how", "in", "is", "it", "its", "my", "of", "on", "or", "our", "she", "that", "the",
    "their", "them", "they", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "will", "with", "you", "your",
})


def _tokenize_bm25(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS]


class BM25Index:
    """Standard Okapi BM25 index (k1=1.5, b=0.75) with query-length-normalized gating score."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.toks = [_tokenize_bm25(d) for d in docs]
        self.N = len(docs)
        self.doc_len = np.array([len(t) for t in self.toks], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.N > 0 else 1.0
        df = Counter()
        self.inv: dict[str, list[tuple[int, int]]] = {}
        for i, tok_list in enumerate(self.toks):
            tf = Counter(tok_list)
            for term, c in tf.items():
                df[term] += 1
                self.inv.setdefault(term, []).append((i, c))
        self.idf = {
            term: math.log((self.N - n_q + 0.5) / (n_q + 0.5) + 1.0)
            for term, n_q in df.items()
        }

    def query(self, q_text: str, k: int = 3) -> tuple[list[int], float]:
        """Return (top_k_indices_chronological, norm_top1_score)."""
        if self.N == 0:
            return [], 0.0
        q_terms = set(_tokenize_bm25(q_text))
        if not q_terms:
            return [], 0.0
        scores = np.zeros(self.N, dtype=np.float64)
        for term in q_terms:
            postings = self.inv.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for doc_idx, tf in postings:
                dl = self.doc_len[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        if scores.max() <= 0.0:
            return [], 0.0
        top_idx = np.argpartition(scores, -min(k, self.N))[-min(k, self.N):]
        top_idx = sorted([int(i) for i in top_idx if scores[i] > 0.0], key=lambda i: (-scores[i], i))
        norm_top1 = float(scores[top_idx[0]]) / max(1, len(q_terms)) if top_idx else 0.0
        return sorted(top_idx), norm_top1




def build_world_records(seed: int, tok, stories, has_bos: bool, val_override: bool = False):
    meta, seqs = W.make_world(seed, tok, stories, kind="val" if val_override else "eval")
    tpls = meta["templates"]
    skip = 1 if has_bos else 0
    people = meta["people"]
    answers = meta["answers"]
    updates = meta["updates"]

    stmt_by_fact, upd_by_fact = {}, {}
    q_held, unrel_seqs, t4_seqs = [], [], []

    for s in seqs:
        g = s["group"]
        if g == "stmt":
            f = s["fact"]
            r_i, p_i = f // W.N_PEOPLE, f % W.N_PEOPLE
            rel = W.RELS[r_i]
            stmt_by_fact[f] = {
                "fact": f, "rel_i": r_i, "person_i": p_i, "person": people[p_i],
                "raw": tok.decode(s["ids"][skip:], skip_special_tokens=True).strip(),
                "clean": (tpls[rel][s["var"]].format(n=people[p_i]) + answers[rel][p_i] + ".").strip(),
            }
        elif g == "upd":
            f = s["fact"]
            r_i, p_i = f // W.N_PEOPLE, f % W.N_PEOPLE
            rel = W.RELS[r_i]
            upd_by_fact[f] = {
                "fact": f, "rel_i": r_i, "person_i": p_i, "person": people[p_i],
                "raw": tok.decode(s["ids"][skip:], skip_special_tokens=True).strip(),
                "clean": (tpls[rel][s["var"]].format(n=people[p_i]) + updates[f] + ".").strip(),
            }
        elif g == "q_held":
            f = s["fact"]
            r_i, p_i = f // W.N_PEOPLE, f % W.N_PEOPLE
            q_ids_nobos = s["ids"][skip:s["a0"]]
            ans_ids = s["ids"][s["a0"]:s["a0"] + s["na"]]
            q_held.append({
                "fact": f, "rel_i": r_i, "person_i": p_i, "person": people[p_i],
                "q_ids": q_ids_nobos, "ans_ids": ans_ids,
                "q_text": tok.decode(q_ids_nobos, skip_special_tokens=True).strip(),
            })
        elif g == "unrel":
            unrel_seqs.append(s["ids"])
        elif g == "t4":
            t4_seqs.append(s["ids"])

    unrel_toks = []
    for ids in unrel_seqs:
        for t in ids[skip:]:
            unrel_toks.append(t)
            if len(unrel_toks) >= 16000:
                break
        if len(unrel_toks) >= 16000:
            break
    unrel_text = tok.decode(unrel_toks, skip_special_tokens=True)
    unrel_sents = [x.strip() + "." for x in unrel_text.split(".") if len(x.strip().split()) >= 4]

    t4_trim, t4_count = [], 0
    for ids in t4_seqs:
        pred_n = max(0, len(ids) - skip - 1)
        if t4_count >= 20000:
            break
        take = min(pred_n, 20000 - t4_count)
        t4_trim.append((ids, take))
        t4_count += take

    upd_targets = {f: tok.encode(ans_s, add_special_tokens=False) for f, ans_s in updates.items()}
    return {
        "people": people,
        "city_ids": meta["city_ids"],
        "job_ids": meta["job_ids"],
        "stmt_list": [stmt_by_fact[f] for f in range(len(stmt_by_fact))],
        "upd_list": [upd_by_fact[f] for f in sorted(upd_by_fact.keys())],
        "upd_targets": upd_targets,
        "q_held": q_held,
        "unrel_sents": unrel_sents,
        "t4_trim": t4_trim,
    }


def _sync(dev: torch.device):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def _free_mem(dev: torch.device):
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()


def _score_hidden_slices(model, h_slices: list[torch.Tensor], orig_indices: list[int],
                         ans_list: list[list[int]], rel_list: list[int],
                         cons_t: dict[int, torch.Tensor], free_ok: np.ndarray,
                         cons_ok: np.ndarray, alt_ok: np.ndarray,
                         alt_first_toks: list[int] | None):
    """Run lm_head ONLY on gathered answer prediction states (< 50 MB total logits)."""
    h_flat = torch.cat(h_slices, dim=0)
    lg_flat = model.lm_head(h_flat).float()
    pos = 0
    for oi in orig_indices:
        ans = ans_list[oi]
        al = len(ans)
        pos_slice = lg_flat[pos:pos + al]
        pos += al
        pred_toks = pos_slice.argmax(-1).tolist()
        free_ok[oi] = (pred_toks[0] == ans[0])
        if alt_first_toks is not None:
            alt_ok[oi] = (pred_toks[0] == alt_first_toks[oi])
        rel_i = rel_list[oi]
        if rel_i in cons_t:
            ct = cons_t[rel_i]
            best_c = int(ct[pos_slice[0, ct].argmax(-1)].item())
            cons_ok[oi] = (best_c == ans[0])
        else:
            cons_ok[oi] = (pred_toks == ans)
    del h_flat, lg_flat


@torch.no_grad()
def score_queries_batched(model, dev: torch.device, query_seqs: list[list[int]], ans_list: list[list[int]],
                          rel_list: list[int], cons_t: dict[int, torch.Tensor], bs: int = 32,
                          alt_first_toks: list[int] | None = None):
    """Score queries once via model.model() + sliced lm_head (no full-sequence logit allocation)."""
    n = len(query_seqs)
    full_seqs = [q + a[:-1] for q, a in zip(query_seqs, ans_list)]
    q_lens = [len(q) for q in query_seqs]
    a_lens = [len(a) for a in ans_list]

    free_ok = np.zeros(n, dtype=bool)
    cons_ok = np.zeros(n, dtype=bool)
    alt_ok = np.zeros(n, dtype=bool)
    total_toks = sum(q_lens)

    order = sorted(range(n), key=lambda i: len(full_seqs[i]))
    _sync(dev)
    t0 = time.perf_counter()
    for start in range(0, n, bs):
        idx = order[start:start + bs]
        T = max(len(full_seqs[i]) for i in idx)
        inp = torch.zeros((len(idx), T), dtype=torch.long, device=dev)
        mask = torch.zeros((len(idx), T), dtype=torch.long, device=dev)
        for bi, orig_i in enumerate(idx):
            seq = full_seqs[orig_i]
            inp[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
            mask[bi, :len(seq)] = 1
        h = model.model(input_ids=inp, attention_mask=mask).last_hidden_state
        h_slices = [h[bi, q_lens[oi] - 1:q_lens[oi] - 1 + a_lens[oi]] for bi, oi in enumerate(idx)]
        _score_hidden_slices(model, h_slices, idx, ans_list, rel_list, cons_t,
                             free_ok, cons_ok, alt_ok, alt_first_toks)
        del h, inp, mask, h_slices
    _sync(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return free_ok, cons_ok, alt_ok, total_toks / max(1, n), elapsed_ms / max(1, n)


@torch.no_grad()
def build_prefix_cache(model, dev: torch.device, prefix_ids: list[int]):
    """Encode prefix once via model.model (zero lm_head memory allocation)."""
    inp = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
    _sync(dev)
    t0 = time.perf_counter()
    out = model.model(input_ids=inp, use_cache=True)
    _sync(dev)
    ms = (time.perf_counter() - t0) * 1000.0
    pkv = out.past_key_values
    del out, inp
    return pkv, len(prefix_ids), ms


@torch.no_grad()
def verify_prefix_cache(model, dev: torch.device, pkv, prefix_ids: list[int], q_ids: list[int], is_fp32: bool):
    """Mandatory seed-0 verification comparing prefix KV cache vs uncached forward + ForCausalLM equality."""
    full_t = torch.tensor([prefix_ids + q_ids], dtype=torch.long, device=dev)
    q_t = torch.tensor([q_ids], dtype=torch.long, device=dev)
    P, Q = len(prefix_ids), len(q_ids)
    # Also confirm ForCausalLM(logits_to_keep=1) matches model.lm_head(model.model().last_hidden_state[-1:])
    lg_full = model.lm_head(model.model(input_ids=full_t).last_hidden_state[0, -1:]).squeeze(0).float().cpu()
    lg_ref = model(input_ids=full_t, logits_to_keep=1).logits[0, -1].float().cpu()
    head_diff = float((lg_full - lg_ref).abs().max())
    assert head_diff == 0.0 or head_diff < 1e-4, f"lm_head(last_hidden_state) != ForCausalLM logits_to_keep=1: {head_diff}"

    pkv_c = copy.deepcopy(pkv)
    pos = torch.arange(P, P + Q, device=dev)
    amask = torch.ones((1, P + Q), dtype=torch.long, device=dev)
    h_kv = model.model(input_ids=q_t, attention_mask=amask, cache_position=pos, cache=pkv_c, use_cache=True).last_hidden_state
    lg_kv = model.lm_head(h_kv[0, -1:]).squeeze(0).float().cpu()
    del pkv_c, h_kv, full_t, q_t, amask

    max_abs = float((lg_full - lg_kv).abs().max())
    mean_abs = float((lg_full - lg_kv).abs().mean())
    p1, p2 = F.log_softmax(lg_full, -1), F.log_softmax(lg_kv, -1)
    kl = float((p1.exp() * (p1 - p2)).sum())
    cos = float(F.cosine_similarity(lg_full, lg_kv, dim=0))
    arg_eq = int(lg_full.argmax()) == int(lg_kv.argmax())
    if is_fp32:
        assert max_abs < 1e-3, f"FP32 KV mismatch max_abs={max_abs}"
    else:
        assert mean_abs < 0.05 and kl < 0.005 and cos > 0.999, (
            f"BF16 KV mismatch mean_abs={mean_abs}, kl={kl}, cos={cos}, max_abs={max_abs}"
        )
    return {"max_abs": max_abs, "mean_abs": mean_abs, "kl": kl, "cos": cos,
            "argmax_match": arg_eq, "head_slice_diff": head_diff}


@torch.no_grad()
def score_queries_with_prefix_cache(model, dev: torch.device, pkv, prefix_len: int,
                                    suffix_seqs: list[list[int]], ans_list: list[list[int]],
                                    rel_list: list[int], cons_t: dict[int, torch.Tensor], bs: int = 16,
                                    alt_first_toks: list[int] | None = None):
    """Score suffix queries against prefix KV cache via model.model() + sliced lm_head."""
    n = len(suffix_seqs)
    full_suf = [q + a[:-1] for q, a in zip(suffix_seqs, ans_list)]
    q_lens = [len(q) for q in suffix_seqs]
    a_lens = [len(a) for a in ans_list]
    free_ok = np.zeros(n, dtype=bool)
    cons_ok = np.zeros(n, dtype=bool)
    alt_ok = np.zeros(n, dtype=bool)

    by_len: dict[int, list[int]] = {}
    for i, seq in enumerate(full_suf):
        by_len.setdefault(len(seq), []).append(i)

    _sync(dev)
    t0 = time.perf_counter()
    for suf_len, indices in by_len.items():
        pos = torch.arange(prefix_len, prefix_len + suf_len, device=dev)
        for start in range(0, len(indices), bs):
            chunk = indices[start:start + bs]
            b = len(chunk)
            inp = torch.tensor([full_suf[i] for i in chunk], dtype=torch.long, device=dev)
            amask = torch.ones((b, prefix_len + suf_len), dtype=torch.long, device=dev)
            pkv_b = copy.deepcopy(pkv)
            if b > 1:
                pkv_b.batch_repeat_interleave(b)
            h = model.model(input_ids=inp, attention_mask=amask, cache_position=pos,
                            cache=pkv_b, use_cache=True).last_hidden_state
            h_slices = [h[bi, q_lens[oi] - 1:q_lens[oi] - 1 + a_lens[oi]] for bi, oi in enumerate(chunk)]
            _score_hidden_slices(model, h_slices, chunk, ans_list, rel_list, cons_t,
                                 free_ok, cons_ok, alt_ok, alt_first_toks)
            del h, inp, amask, pkv_b, h_slices
    _sync(dev)
    ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, n)
    mean_prompt_toks = prefix_len + float(np.mean(q_lens))
    return free_ok, cons_ok, alt_ok, mean_prompt_toks, ms_per_q


def agg_rel_metrics(free_ok: np.ndarray, cons_ok: np.ndarray, rel_arr: np.ndarray, indices: list[int] | np.ndarray):
    idx = np.asarray(indices, dtype=np.int64)
    per_r_f = [float(free_ok[idx][rel_arr[idx] == r].mean()) for r in range(3) if (rel_arr[idx] == r).any()]
    per_r_c = [float(cons_ok[idx][rel_arr[idx] == r].mean()) for r in range(3) if (rel_arr[idx] == r).any()]
    return float(np.mean(per_r_f)), float(np.mean(per_r_c))


def make_prompt_ids(tok, ctx_text: str, q_ids_nobos: list[int], bos_prefix: list[int]) -> list[int]:
    if not ctx_text:
        return bos_prefix + q_ids_nobos
    return bos_prefix + tok.encode(ctx_text + "\n", add_special_tokens=False) + q_ids_nobos


def _kl_from_hidden_pairs(model, dev: torch.device, h_b: torch.Tensor, h_e: torch.Tensor,
                          tgt: torch.Tensor, tok_chunk: int = 64) -> tuple[float, float, float, int]:
    """Compute exact KL, base/edit NLL sums, and top1 changes in bounded 64-token lm_head slices."""
    kl_s, lb_s, le_s, tc_s = 0.0, 0.0, 0.0, 0
    for i in range(0, len(tgt), tok_chunk):
        lg_b = model.lm_head(h_b[i:i + tok_chunk]).float()
        lg_e = model.lm_head(h_e[i:i + tok_chunk]).float()
        t_c = tgt[i:i + tok_chunk]
        lp_b = F.log_softmax(lg_b, -1)
        lp_e = F.log_softmax(lg_e, -1)
        kl_s += float((lp_b.exp() * (lp_b - lp_e)).sum().item())
        lb_s += float(F.nll_loss(lp_b, t_c, reduction="sum").item())
        le_s += float(F.nll_loss(lp_e, t_c, reduction="sum").item())
        tc_s += int((lg_b.argmax(-1) != lg_e.argmax(-1)).sum().item())
        del lg_b, lg_e, lp_b, lp_e
    return kl_s, lb_s, le_s, tc_s


def _loss_from_hidden(model, h_b: torch.Tensor, tgt: torch.Tensor, tok_chunk: int = 64) -> float:
    lb_s = 0.0
    for i in range(0, len(tgt), tok_chunk):
        lg_b = model.lm_head(h_b[i:i + tok_chunk]).float()
        lb_s += float(F.nll_loss(F.log_softmax(lg_b, -1), tgt[i:i + tok_chunk], reduction="sum").item())
        del lg_b
    return lb_s


@torch.no_grad()
def eval_bm25_t4_kl_batched(model, tok, dev: torch.device, bm: BM25Index, t4_trim: list[tuple[list[int], int]],
                             skip: int, bos_prefix: list[int], k: int = 3, score_thr: float = 0.0, bs: int = 8):
    """Evaluate exact 20k-token T4 KL for BM25 top-k prepend using sliced 64-token lm_head chunks."""
    items = [(ids, take) for ids, take in t4_trim if take > 0]
    n_tok = sum(take for _, take in items)
    kl_ung, n_open_ung, top_chg_ung, loss_e_ung, loss_b_sum = 0.0, 0, 0, 0.0, 0.0
    kl_gat, n_open_gat, top_chg_gat, loss_e_gat = 0.0, 0, 0, 0.0

    for start in range(0, len(items), bs):
        chunk = items[start:start + bs]
        seqs_b = [ids[:skip + take + 1] for ids, take in chunk]
        T_b = max(len(s) for s in seqs_b)
        inp_b = torch.zeros((len(chunk), T_b), dtype=torch.long, device=dev)
        mask_b = torch.zeros((len(chunk), T_b), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs_b):
            inp_b[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask_b[bi, :len(s)] = 1
        hb_all = model.model(input_ids=inp_b, attention_mask=mask_b).last_hidden_state

        seqs_e, ctx_lens, meta_e = [], [], []
        hb_slices, tgt_slices, lb_vals = [], [], []
        for bi, (ids, take) in enumerate(chunk):
            hb = hb_all[bi, skip:skip + take]
            tgt = inp_b[bi, skip + 1:skip + 1 + take]
            hb_slices.append(hb)
            tgt_slices.append(tgt)
            q_txt = tok.decode(ids[skip:skip + take], skip_special_tokens=True)
            hit_idx, norm_s = bm.query(q_txt, k=k)
            if not hit_idx:
                lb = _loss_from_hidden(model, hb, tgt)
                loss_b_sum += lb
                loss_e_ung += lb
                loss_e_gat += lb
                lb_vals.append(lb)
            else:
                ctx = "\n".join(bm.docs[i] for i in hit_idx)
                ctx_ids = bos_prefix + tok.encode(ctx + "\n", add_special_tokens=False)
                seqs_e.append(ctx_ids + ids[skip:skip + take + 1])
                ctx_lens.append(len(ctx_ids))
                meta_e.append((bi, take, norm_s >= score_thr))
                lb_vals.append(None)

        if seqs_e:
            T_e = max(len(s) for s in seqs_e)
            inp_e = torch.zeros((len(seqs_e), T_e), dtype=torch.long, device=dev)
            mask_e = torch.zeros((len(seqs_e), T_e), dtype=torch.long, device=dev)
            for ei, s in enumerate(seqs_e):
                inp_e[ei, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                mask_e[ei, :len(s)] = 1
            he_all = model.model(input_ids=inp_e, attention_mask=mask_e).last_hidden_state
            for ei, (bi, take, passes_gate) in enumerate(meta_e):
                c_len = ctx_lens[ei]
                kl, lb, le, tc = _kl_from_hidden_pairs(
                    model, dev, hb_slices[bi], he_all[ei, c_len:c_len + take], tgt_slices[bi])
                loss_b_sum += lb
                kl_ung += kl
                loss_e_ung += le
                top_chg_ung += tc
                n_open_ung += take
                if passes_gate:
                    kl_gat += kl
                    loss_e_gat += le
                    top_chg_gat += tc
                    n_open_gat += take
                else:
                    loss_e_gat += lb
            del he_all, inp_e, mask_e
        del hb_all, inp_b, mask_b, hb_slices, tgt_slices

    return (
        {"mean_kl": kl_ung / max(1, n_tok), "gate_open": n_open_ung / max(1, n_tok),
         "top1_changed": top_chg_ung / max(1, n_tok),
         "loss_rise_rel": (loss_e_ung - loss_b_sum) / max(1e-8, loss_b_sum), "n_tok": n_tok},
        {"mean_kl": kl_gat / max(1, n_tok), "gate_open": n_open_gat / max(1, n_tok),
         "top1_changed": top_chg_gat / max(1, n_tok),
         "loss_rise_rel": (loss_e_gat - loss_b_sum) / max(1e-8, loss_b_sum), "n_tok": n_tok},
    )


@torch.no_grad()
def eval_incontext_t4_kl_batched(model, dev: torch.device, pkv, prefix_len: int, t4_trim: list[tuple[list[int], int]],
                                 skip: int, bs: int = 8):
    """Evaluate exact 20k-token T4 KL under In-Context prefix KV cache using 64-token lm_head chunks."""
    items = [(ids, take) for ids, take in t4_trim if take > 0]
    n_tok = sum(take for _, take in items)
    kl_sum, top_chg, loss_e_sum, loss_b_sum = 0.0, 0, 0.0, 0.0
    for start in range(0, len(items), bs):
        chunk = items[start:start + bs]
        b = len(chunk)
        seqs_b = [ids[:skip + take + 1] for ids, take in chunk]
        sufs = [ids[skip:skip + take + 1] for ids, take in chunk]
        T_b = max(len(s) for s in seqs_b)
        inp_b = torch.zeros((b, T_b), dtype=torch.long, device=dev)
        mask_b = torch.zeros((b, T_b), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs_b):
            inp_b[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask_b[bi, :len(s)] = 1
        hb_all = model.model(input_ids=inp_b, attention_mask=mask_b).last_hidden_state

        T_s = max(len(s) for s in sufs)
        inp_s = torch.zeros((b, T_s), dtype=torch.long, device=dev)
        suf_mask = torch.zeros((b, T_s), dtype=torch.long, device=dev)
        for bi, s in enumerate(sufs):
            inp_s[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            suf_mask[bi, :len(s)] = 1
        amask = torch.cat([torch.ones((b, prefix_len), dtype=torch.long, device=dev), suf_mask], dim=1)
        pos = torch.arange(prefix_len, prefix_len + T_s, device=dev)
        pkv_b = copy.deepcopy(pkv)
        if b > 1:
            pkv_b.batch_repeat_interleave(b)
        he_all = model.model(input_ids=inp_s, attention_mask=amask, cache_position=pos,
                             cache=pkv_b, use_cache=True).last_hidden_state
        for bi, (_, take) in enumerate(chunk):
            kl, lb, le, tc = _kl_from_hidden_pairs(
                model, dev, hb_all[bi, skip:skip + take], he_all[bi, :take], inp_b[bi, skip + 1:skip + 1 + take])
            kl_sum += kl
            loss_b_sum += lb
            loss_e_sum += le
            top_chg += tc
        del hb_all, he_all, pkv_b, inp_b, mask_b, inp_s, suf_mask, amask
    return {
        "mean_kl": kl_sum / max(1, n_tok), "gate_open": 1.0,
        "top1_changed": top_chg / max(1, n_tok),
        "loss_rise_rel": (loss_e_sum - loss_b_sum) / max(1e-8, loss_b_sum), "n_tok": n_tok,
    }


def tune_bm25_threshold_val200(tok, stories, has_bos: bool) -> dict:
    skip = 1 if has_bos else 0
    rec = build_world_records(W.VAL_SEED, tok, stories, has_bos, val_override=True)
    bm = BM25Index([x["raw"] for x in rec["stmt_list"]])
    q_scores = np.array([bm.query(q["q_text"], k=3)[1] for q in rec["q_held"]], dtype=np.float64)
    t4_scores = np.array([bm.query(tok.decode(ids[skip:skip + take], skip_special_tokens=True), k=3)[1]
                          for ids, take in rec["t4_trim"] if take > 0], dtype=np.float64)
    t4_max = float(t4_scores.max()) if len(t4_scores) else 0.0
    q_min = float(q_scores.min())
    if q_min > t4_max:
        best_thr = 0.5 * (t4_max + q_min)
    else:
        cands = sorted(set(t4_scores.tolist() + q_scores.tolist()))
        best_thr = t4_max + 1e-6
        for c in cands:
            if float((t4_scores >= c).mean()) <= 0.01:
                best_thr = float(c)
                break
    return {
        "bm25_thr": float(best_thr),
        "val_q_min": q_min,
        "val_q_med": float(np.median(q_scores)),
        "val_q_pass_rate": float((q_scores >= best_thr).mean()),
        "val_t4_max": t4_max,
        "val_t4_open_rate": float((t4_scores >= best_thr).mean()),
    }



def run_seed(seed: int, model, tok, dev: torch.device, stories, has_bos: bool, is_fp32: bool,
             bm25_thr: float):
    ts0 = time.time()
    skip = 1 if has_bos else 0
    bos_prefix = [tok.bos_token_id] if has_bos else []
    rec = build_world_records(seed, tok, stories, has_bos, val_override=False)

    q_held = rec["q_held"]
    n_q = len(q_held)
    rel_arr = np.array([q["rel_i"] for q in q_held], dtype=np.int64)
    cons_t = {
        0: torch.tensor(rec["city_ids"], dtype=torch.long, device=dev),
        1: torch.tensor(rec["job_ids"], dtype=torch.long, device=dev),
    }
    q_ids_list = [q["q_ids"] for q in q_held]
    ans_list = [q["ans_ids"] for q in q_held]
    rel_list = [q["rel_i"] for q in q_held]

    upd_facts = set(rec["upd_targets"].keys())
    upd_idx = [i for i, q in enumerate(q_held) if q["fact"] in upd_facts]
    rest_idx = [i for i, q in enumerate(q_held) if q["fact"] not in upd_facts]
    new_ans_t2 = [rec["upd_targets"][q["fact"]] if q["fact"] in upd_facts else q["ans_ids"] for q in q_held]
    old_first_t2 = [q["ans_ids"][0] for q in q_held]
    out = {"kv_check": None, "arms": {}}

    # 1. Base-ZeroShot
    f0, c0, _, tok0, ms0 = score_queries_batched(model, dev, [bos_prefix + q for q in q_ids_list], ans_list, rel_list, cons_t, bs=32)
    hf0, hc0 = agg_rel_metrics(f0, c0, rel_arr, np.arange(n_q))
    out["arms"]["Base-ZeroShot"] = {"t1_held_free": hf0, "t1_held_cons": hc0, "prompt_tokens": tok0, "ms_per_query_batched": ms0}
    print(f"    [s{seed}] Base-ZeroShot={hf0:.4f} ({time.time() - ts0:.1f}s)", flush=True)

    # 2. RAG-ExactName
    tr0 = time.perf_counter()
    stmt_by_person: dict[str, list[str]] = {}
    for x in rec["stmt_list"]:
        stmt_by_person.setdefault(x["person"], []).append(x["raw"])
    t1_hits = [list(stmt_by_person.get(q["person"], [])) for q in q_held]
    t1_prompts = [make_prompt_ids(tok, "\n".join(h), q["q_ids"], bos_prefix) for h, q in zip(t1_hits, q_held)]
    t1_ret_ms = (time.perf_counter() - tr0) * 1000.0 / n_q
    f_ex1, c_ex1, _, tok_ex1, ms_ex1 = score_queries_batched(model, dev, t1_prompts, ans_list, rel_list, cons_t, bs=32)
    hf_ex1, hc_ex1 = agg_rel_metrics(f_ex1, c_ex1, rel_arr, np.arange(n_q))

    stmt_upd_by_person = {k: list(v) for k, v in stmt_by_person.items()}
    for x in rec["upd_list"]:
        stmt_upd_by_person.setdefault(x["person"], []).append(x["raw"])
    t2_prompts = [make_prompt_ids(tok, "\n".join(stmt_upd_by_person.get(q["person"], [])), q["q_ids"], bos_prefix) for q in q_held]
    f_ex2_n, c_ex2_n, f_ex2_o, _, _ = score_queries_batched(
        model, dev, t2_prompts, new_ans_t2, rel_list, cons_t, bs=32, alt_first_toks=old_first_t2)
    t2_on_ex, _ = agg_rel_metrics(f_ex2_n, c_ex2_n, rel_arr, upd_idx)
    t2_oo_ex, _ = agg_rel_metrics(f_ex2_o, f_ex2_o, rel_arr, upd_idx)
    t2_un_ex, _ = agg_rel_metrics(f_ex2_n, c_ex2_n, rel_arr, rest_idx)

    f_ex3, c_ex3 = f_ex1.copy(), c_ex1.copy()
    chg_idx, chg_prompts = [], []
    for i, q in enumerate(q_held):
        extra = [us for us in rec["unrel_sents"] if q["person"] in us]
        if extra:
            chg_idx.append(i)
            chg_prompts.append(make_prompt_ids(tok, "\n".join(t1_hits[i] + extra), q["q_ids"], bos_prefix))
    if chg_idx:
        fc, cc, _, _, _ = score_queries_batched(
            model, dev, chg_prompts, [ans_list[i] for i in chg_idx], [rel_list[i] for i in chg_idx], cons_t, bs=32)
        for bi, orig_i in enumerate(chg_idx):
            f_ex3[orig_i], c_ex3[orig_i] = fc[bi], cc[bi]
    hf_ex3, hc_ex3 = agg_rel_metrics(f_ex3, c_ex3, rel_arr, np.arange(n_q))
    out["arms"]["RAG-ExactName"] = {
        "t1_held_free": hf_ex1, "t1_held_cons": hc_ex1,
        "t2_over_new": t2_on_ex, "t2_over_old": t2_oo_ex, "t2_untouched_free": t2_un_ex,
        "t3_held_free": hf_ex3, "t3_held_cons": hc_ex3, "t3_ret": hf_ex3 / max(1e-8, hf_ex1),
        "t3_unrel_collisions": len(chg_idx),
        "t4_mean_kl": 0.0, "t4_gate_open": 0.0,
        "prompt_tokens": tok_ex1, "ms_per_query_batched": ms_ex1 + t1_ret_ms,
    }
    print(f"    [s{seed}] RAG-ExactName={hf_ex1:.4f} T2_new={t2_on_ex:.4f} ({time.time() - ts0:.1f}s)", flush=True)

    # 3. RAG-BM25 (k=1 and k=3)
    docs_t1 = [x["raw"] for x in rec["stmt_list"]]
    docs_t2 = docs_t1 + [x["raw"] for x in rec["upd_list"]]
    docs_t3 = docs_t1 + rec["unrel_sents"]
    bm_t1, bm_t2, bm_t3 = BM25Index(docs_t1), BM25Index(docs_t2), BM25Index(docs_t3)

    for k_ret in (1, 3):
        tr0 = time.perf_counter()
        q_res1 = [bm_t1.query(q["q_text"], k=k_ret) for q in q_held]
        pr_1 = [make_prompt_ids(tok, "\n".join(bm_t1.docs[i] for i in hits), q["q_ids"], bos_prefix)
                for (hits, _), q in zip(q_res1, q_held)]
        ret_ms1 = (time.perf_counter() - tr0) * 1000.0 / n_q
        fb1, cb1, _, tokb1, msb1 = score_queries_batched(model, dev, pr_1, ans_list, rel_list, cons_t, bs=32)
        hfb1, hcb1 = agg_rel_metrics(fb1, cb1, rel_arr, np.arange(n_q))

        pr_2 = [make_prompt_ids(tok, "\n".join(bm_t2.docs[i] for i in bm_t2.query(q["q_text"], k=k_ret)[0]), q["q_ids"], bos_prefix) for q in q_held]
        fb2_n, cb2_n, fb2_o, _, _ = score_queries_batched(
            model, dev, pr_2, new_ans_t2, rel_list, cons_t, bs=32, alt_first_toks=old_first_t2)
        t2_on_b, _ = agg_rel_metrics(fb2_n, cb2_n, rel_arr, upd_idx)
        t2_oo_b, _ = agg_rel_metrics(fb2_o, fb2_o, rel_arr, upd_idx)
        t2_un_b, _ = agg_rel_metrics(fb2_n, cb2_n, rel_arr, rest_idx)

        pr_3 = [make_prompt_ids(tok, "\n".join(bm_t3.docs[i] for i in bm_t3.query(q["q_text"], k=k_ret)[0]), q["q_ids"], bos_prefix) for q in q_held]
        fb3, cb3, _, _, _ = score_queries_batched(model, dev, pr_3, ans_list, rel_list, cons_t, bs=32)
        hfb3, hcb3 = agg_rel_metrics(fb3, cb3, rel_arr, np.arange(n_q))

        arm_res = {
            "t1_held_free": hfb1, "t1_held_cons": hcb1,
            "t2_over_new": t2_on_b, "t2_over_old": t2_oo_b, "t2_untouched_free": t2_un_b,
            "t3_held_free": hfb3, "t3_held_cons": hcb3, "t3_ret": hfb3 / max(1e-8, hfb1),
            "prompt_tokens": tokb1, "ms_per_query_batched": msb1 + ret_ms1,
        }
        if k_ret == 3:
            t4_ung, t4_gat = eval_bm25_t4_kl_batched(model, tok, dev, bm_t1, rec["t4_trim"], skip, bos_prefix, k=3, score_thr=bm25_thr, bs=8)
            arm_res["t4_ungated"] = t4_ung
            gate_mask = np.array([s1 >= bm25_thr for _, s1 in q_res1], dtype=bool)
            fg1 = np.where(gate_mask, fb1, f0)
            cg1 = np.where(gate_mask, cb1, c0)
            hfg1, hcg1 = agg_rel_metrics(fg1, cg1, rel_arr, np.arange(n_q))
            out["arms"]["RAG-BM25-Gated (k=3)"] = {
                "t1_held_free": hfg1, "t1_held_cons": hcg1,
                "t1_gate_pass_rate": float(gate_mask.mean()),
                "t4": t4_gat, "bm25_thr": bm25_thr,
            }
        out["arms"][f"RAG-BM25 (k={k_ret})"] = arm_res
        print(f"    [s{seed}] RAG-BM25(k={k_ret})={hfb1:.4f} T2_new={t2_on_b:.4f} T3={hfb3:.4f} ({time.time() - ts0:.1f}s)", flush=True)

    _free_mem(dev)

    # 4. In-Context Clean Facts (~9k tokens) and Full Stream (~18k tokens)
    for ic_name, key in (("In-Context (Clean Facts)", "clean"), ("In-Context (Full Stream)", "raw")):
        ctx_t1 = "\n".join(x[key] for x in rec["stmt_list"])
        pref_t1 = bos_prefix + tok.encode(ctx_t1 + "\n", add_special_tokens=False)
        pkv1, plen1, pref_ms1 = build_prefix_cache(model, dev, pref_t1)
        if seed == 0 and key == "raw":
            out["kv_check"] = verify_prefix_cache(model, dev, pkv1, pref_t1, q_ids_list[0], is_fp32)
            print(f"    [s0] kv_check={out['kv_check']}", flush=True)
        fic1, cic1, _, tok_ic1, ms_ic1 = score_queries_with_prefix_cache(
            model, dev, pkv1, plen1, q_ids_list, ans_list, rel_list, cons_t, bs=16)
        hfic1, hcic1 = agg_rel_metrics(fic1, cic1, rel_arr, np.arange(n_q))
        t4_ic = eval_incontext_t4_kl_batched(model, dev, pkv1, plen1, rec["t4_trim"], skip, bs=8) if (key == "clean" or seed == 0) else None
        del pkv1
        _free_mem(dev)

        ctx_t2 = ctx_t1 + "\n" + "\n".join(x[key] for x in rec["upd_list"])
        pref_t2 = bos_prefix + tok.encode(ctx_t2 + "\n", add_special_tokens=False)
        pkv2, plen2, _ = build_prefix_cache(model, dev, pref_t2)
        t2_eval_idx = list(range(n_q)) if key == "clean" else upd_idx
        fic2_n, cic2_n, fic2_o, tok_ic2, _ = score_queries_with_prefix_cache(
            model, dev, pkv2, plen2,
            [q_ids_list[i] for i in t2_eval_idx],
            [new_ans_t2[i] for i in t2_eval_idx],
            [rel_list[i] for i in t2_eval_idx],
            cons_t, bs=16, alt_first_toks=[old_first_t2[i] for i in t2_eval_idx],
        )
        del pkv2
        _free_mem(dev)

        if key == "clean":
            t2_on_ic, _ = agg_rel_metrics(fic2_n, cic2_n, rel_arr, upd_idx)
            t2_oo_ic, _ = agg_rel_metrics(fic2_o, fic2_o, rel_arr, upd_idx)
            t2_un_ic, _ = agg_rel_metrics(fic2_n, cic2_n, rel_arr, rest_idx)
        else:
            upd_rel = np.array([rel_list[i] for i in upd_idx], dtype=np.int64)
            loc_idx = np.arange(len(upd_idx))
            t2_on_ic, _ = agg_rel_metrics(fic2_n, cic2_n, upd_rel, loc_idx)
            t2_oo_ic, _ = agg_rel_metrics(fic2_o, fic2_o, upd_rel, loc_idx)
            t2_un_ic = None

        arm_ic = {
            "t1_held_free": hfic1, "t1_held_cons": hcic1,
            "t2_over_new": t2_on_ic, "t2_over_old": t2_oo_ic,
            "prompt_tokens_t1": tok_ic1, "prompt_tokens_t2": tok_ic2,
            "prefix_encode_ms_t1": pref_ms1, "ms_per_query_kv_batched": ms_ic1,
            "ms_per_query_amortized_t1": ms_ic1 + pref_ms1 / n_q,
        }
        if t2_un_ic is not None:
            arm_ic["t2_untouched_free"] = t2_un_ic
        if t4_ic is not None:
            arm_ic["t4_ungated"] = t4_ic
        out["arms"][ic_name] = arm_ic
        print(f"    [s{seed}] {ic_name}={hfic1:.4f} T2_new={t2_on_ic:.4f} toks={tok_ic1:.0f} ({time.time() - ts0:.1f}s)", flush=True)

    return out


def summarize(per_seed: dict[str, dict]) -> dict:
    seeds = sorted(int(s) for s in per_seed)
    arms = list(per_seed["0"]["arms"].keys())
    summary = {}
    for arm in arms:
        sample = per_seed["0"]["arms"][arm]
        s_out = {}
        for k, v in sample.items():
            if isinstance(v, (int, float)):
                vals = [float(per_seed[str(s)]["arms"][arm][k]) for s in seeds if k in per_seed[str(s)]["arms"][arm]]
                s_out[k] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
            elif isinstance(v, dict):
                s_out[k] = {}
                for sk in v:
                    if isinstance(v[sk], (int, float)):
                        vals = [float(per_seed[str(s)]["arms"][arm][k][sk]) for s in seeds if k in per_seed[str(s)]["arms"][arm]]
                        s_out[k][sk] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
        summary[arm] = s_out
    return summary


def time_slotdam_streaming(spec: ModelSpec, model, tok, dev, q_texts: list[str]) -> dict:
    """Single-query latency of the released memory (one forward pass per query, 720 slots)."""
    from .inference import RELEASES, SlotMemory
    if spec.tag not in RELEASES:
        return {}
    repo = RELEASES[spec.tag]["repo"]
    out = {}
    for label, prof in RELEASES[spec.tag]["timing_profiles"]:
        mem = SlotMemory(model, tok, repo, seed=0, profile=prof, device=dev)
        for i in range(60):
            mem.remember(f"The home city of TestPerson{i} is", " Tokyo")
        if mem.mem.m < 720:   # pad to the size of a full world with random slots
            s_rand = F.normalize(torch.randn(720 - mem.mem.m, mem.mem.Ks.shape[1]), dim=1)
            r_rand = F.normalize(torch.randn(720 - mem.mem.m, mem.mem.Kr_cache.shape[1]), dim=1)
            mem.mem.Ks0[mem.mem.m:720] = s_rand
            mem.mem.Ks[mem.mem.m:720] = s_rand
            mem.mem.Kr_cache[mem.mem.m:720] = r_rand
            mem.mem.V[mem.mem.m:720] = r_rand
            mem.mem.m = mem.mem.allocs = 720
        for qt in q_texts[:10]:
            mem.predict_next(qt)
        _sync(dev)
        t0 = time.perf_counter()
        for qt in q_texts[:100]:
            mem.predict_next(qt)
        _sync(dev)
        out[label] = {"ms_per_query_stream": (time.perf_counter() - t0) * 10.0,
                      "prompt_tokens": float(np.mean([len(tok.encode(q)) for q in q_texts[:100]]))}
    return out


def run_baselines(spec: ModelSpec, seeds=W.EVAL_SEEDS, out_dir: str = "runs", timing: bool = True, log=print) -> dict:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    partial_path = os.path.join(out_dir, f"baselines_{spec.tag}_partial.json")
    out_path = os.path.join(out_dir, f"baselines_{spec.tag}.json")
    dev = pick_device()
    tok, model = load_model_and_tok(spec, dev)
    has_bos, is_fp32 = spec.has_bos, spec.dtype == "float32"
    stories = W.load_stories()
    val_bm25 = tune_bm25_threshold_val200(tok, stories, has_bos)
    log(f"[{spec.tag}] dev={dev} dtype={spec.dtype} val_bm25={val_bm25}")
    per_seed = json.load(open(partial_path)).get("per_seed", {}) if os.path.exists(partial_path) else {}
    for seed in seeds:
        if str(seed) in per_seed:
            continue
        ts = time.time()
        per_seed[str(seed)] = run_seed(seed, model, tok, dev, stories, has_bos, is_fp32, val_bm25["bm25_thr"])
        json.dump({"model": spec.tag, "per_seed": per_seed}, open(partial_path, "w"))
        log(f"  seed {seed} done in {time.time() - ts:.1f}s")
    slot_timing = {}
    if timing:
        rec0 = build_world_records(0, tok, stories, has_bos, val_override=False)
        slot_timing = time_slotdam_streaming(spec, model, tok, dev, [q["q_text"] for q in rec0["q_held"][:120]])
    out = {"model": spec.tag, "hf_id": spec.hf_id, "revision": spec.revision, "val_bm25": val_bm25,
           "slotdam_streaming_timing": slot_timing, "summary": summarize(per_seed), "per_seed": per_seed,
           "secs": round(time.time() - t0, 2)}
    json.dump(out, open(out_path, "w"), indent=2)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    return out
