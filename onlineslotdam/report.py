"""Turn result JSONs into the tables in the README (and the data file the report Space reads)."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

MODEL_ORDER = ("gemma3-270m", "qwen25-1.5b", "gemma3-1b")
MODEL_NAMES = {"gemma3-270m": "Gemma 3 270M (base, fp32)", "qwen25-1.5b": "Qwen2.5-1.5B-Instruct (bf16)",
               "gemma3-1b": "Gemma 3 1B-IT (bf16)"}
ARM_ORDER = ("Float-Delta", "Scalar-PESP", "Spike-PESP", "Ternary-Spike", "FlyHash-Bin", "Ablation-NoBgFilter")
BASELINE_ORDER = ("Base-ZeroShot", "In-Context (Clean Facts)", "In-Context (Full Stream)", "RAG-BM25 (k=1)",
                  "RAG-BM25 (k=3)", "RAG-BM25-Gated (k=3)", "RAG-ExactName")


def _pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def arm_rows(ev: dict) -> list[dict]:
    """One row per memory arm: 5-seed means plus per-seed held-out recall."""
    seeds = [str(s) for s in ev["seeds"]]
    rows = []
    for arm in ARM_ORDER:
        if arm not in ev["summary"]["arms"]:
            continue
        a = ev["summary"]["arms"][arm]
        per = [ev["per_seed"][s]["arms"][arm] for s in seeds]
        held = [p["t1"]["held"]["free"] for p in per]
        kls = [p["t4"]["mean_kl"] for p in per]
        rows.append({
            "arm": arm, "ident": a["t1"]["ident"]["free"], "held_free": a["t1"]["held"]["free"],
            "held_free_sd": float(np.std(held)), "held_free_per_seed": held,
            "held_cons": a["t1"]["held"]["cons"],
            "t2_new": a["t2"]["over_new"], "t2_old": a["t2"]["over_old"], "t2_untouched": a["t2"]["untouched_free"],
            "noise_new": a["t2_noise"]["over_new"], "noise_keep": a["t2_noise"]["distract_keep"],
            "noise_corrupt": a["t2_noise"]["distract_corrupt"], "silence": a["t2_noise"].get("silence", 0.0),
            "t3_held_free": a["t3"]["held_free"], "t3_ret": a["t3"]["held_free"] / max(a["t1"]["held"]["free"], 1e-9),
            "t3_bg_refused": a["t3"].get("added_bg_skips", 0.0),
            "t4_kl_mean": float(np.mean(kls)), "t4_kl_max": float(np.max(kls)),
        })
    return rows


def baseline_rows(bl: dict) -> list[dict]:
    rows = []
    s = bl["summary"]
    for arm in BASELINE_ORDER:
        if arm not in s:
            continue
        a = s[arm]
        g = lambda k: a[k]["mean"] if k in a else None  # noqa: E731
        t4 = a.get("t4_ungated") or a.get("t4")
        t4_kl = t4["mean_kl"]["mean"] if t4 else (a["t4_mean_kl"]["mean"] if "t4_mean_kl" in a else None)
        rows.append({"arm": arm, "held_free": g("t1_held_free"),
                     "held_free_min": a["t1_held_free"]["min"], "held_free_max": a["t1_held_free"]["max"],
                     "held_cons": g("t1_held_cons"), "t2_new": g("t2_over_new"), "t2_old": g("t2_over_old"),
                     "t3_held_free": g("t3_held_free"), "t4_kl": t4_kl,
                     "prompt_tokens": g("prompt_tokens") or g("prompt_tokens_t1")})
    return rows


# Pre-registered outside-baselines study (F4c2): one scorer for every arm, sentence-chunked BM25,
# gates set on seed 200 at matched damage. Result files: results/f4c2/.
F4C2_ARMS = (
    ("base", "Base model, no context"),
    ("incontext", "In-context, all 720 statements"),
    ("bm25_k1", "BM25 RAG (k=1)"),
    ("bm25_k3", "BM25 RAG (k=3)"),
    ("bm25_k3_gated", "BM25 RAG (k=3), score-gated"),
    ("dense_k3", "Dense RAG on the model's own states (k=3)"),
    ("exact_name", "Exact-name RAG (name oracle)"),
    (None, "Embedding RAG (sentence encoder)"),
    ("slot_float", "OnlineSlotDAM Float-Delta"),
    ("slot_ternary", "OnlineSlotDAM Ternary-Spike"),
)


def f4c2_rows(summary: dict, tag: str) -> list[dict]:
    tbl = summary[tag]["table"]
    rows = []
    for key, label in F4C2_ARMS:
        if key is None:
            rows.append({"arm": label, "key": None, "pending": True})
            continue
        a = tbl[key]
        m = lambda k: (a[k]["mean"] if k in a and a[k].get("mean") is not None else None)  # noqa: E731
        ps = a["t1.free"]["per_seed"]
        rows.append({"arm": label, "key": key, "memory": key.startswith("slot"),
                     "held_free": m("t1.free"), "held_free_min": min(ps), "held_free_max": max(ps),
                     "held_cons": m("t1.cons"), "t2_new": m("t2.new"), "t2_old": m("t2.old"),
                     "t3_held_free": None if key.startswith("incontext") else m("t3.free"),
                     "t4_kl": m("t4.kl"), "prompt_tokens": m("tokens")})
    return rows


def load_results(results_dir: str) -> dict:
    out = {}
    for tag in MODEL_ORDER:
        d = os.path.join(results_dir, tag)
        if not os.path.isdir(d):
            continue
        m = {}
        ev = os.path.join(d, f"eval_{tag}.json")
        if os.path.exists(ev):
            m["arms"] = arm_rows(json.load(open(ev)))
            ej = json.load(open(ev))
            m["geometry"] = ej["summary"].get("v1_geom")
        bl = os.path.join(d, f"baselines_{tag}.json")
        if os.path.exists(bl):
            bj = json.load(open(bl))
            m["baselines"] = baseline_rows(bj)
            m["timing"] = bj.get("slotdam_streaming_timing", {})
        f4 = os.path.join(results_dir, "f4c2", "summary_f4c.json")
        if os.path.exists(f4) and tag in json.load(open(f4)):
            s = json.load(open(f4))
            m["baselines"] = f4c2_rows(s, tag)
            m["baselines_verdict"] = s[tag]["verdict"]
        tk = os.path.join(d, f"train_key_{tag}.json")
        if os.path.exists(tk):
            m["keynet"] = json.load(open(tk))["seeds"]
        out[tag] = m
    return out


def arms_markdown(rows) -> str:
    h = ("| Arm | T1 ident | **T1 held-out (free)** | ± sd | T1 held-out (cons.) | T2 new / old / untouched "
         "| T2-noise new / keep | Silence | T3 retention | T4 KL mean / max |\n"
         "| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |\n")
    for r in rows:
        h += (f"| {r['arm']} | {_pct(r['ident'])} | **{_pct(r['held_free'])}** | {100 * r['held_free_sd']:.1f} | "
              f"{_pct(r['held_cons'])} | {_pct(r['t2_new'])} / {_pct(r['t2_old'])} / {_pct(r['t2_untouched'])} | "
              f"{_pct(r['noise_new'])} / {_pct(r['noise_keep'])} | {_pct(r['silence'])} | "
              f"{_pct(r['t3_ret'])} | {r['t4_kl_mean']:.5f} / {r['t4_kl_max']:.5f} |\n")
    return h


def baselines_markdown(rows) -> str:
    h = ("| Method | T1 held-out (free) [min–max] | T1 held-out (cons.) | T2 new / old | T3 held-out | T4 KL | Added prompt tokens |\n"
         "| --- | ---: | ---: | :---: | ---: | ---: | ---: |\n")
    for r in rows:
        if r.get("pending"):
            h += f"| {r['arm']} | *in progress* | | | | | |\n"
            continue
        b = "**" if r.get("memory") else ""
        kl = "—" if r["t4_kl"] is None else f"{r['t4_kl']:.4f}"
        tk = "—" if r["prompt_tokens"] is None else f"{r['prompt_tokens']:,.0f}"
        h += (f"| {b}{r['arm']}{b} | {b}{_pct(r['held_free'])}{b} [{_pct(r['held_free_min'])}–{_pct(r['held_free_max'])}] | "
              f"{_pct(r['held_cons'])} | {_pct(r['t2_new'])} / {_pct(r.get('t2_old'))} | {_pct(r['t3_held_free'])} | {kl} | {tk} |\n")
    return h


def print_tables(results_dir: str = "results") -> None:
    res = load_results(results_dir)
    for tag, m in res.items():
        print(f"\n### {MODEL_NAMES[tag]}\n")
        if "arms" in m:
            print(arms_markdown(m["arms"]))
        if "baselines" in m:
            print(baselines_markdown(m["baselines"]))


def print_eval(ev: dict) -> None:
    print(arms_markdown(arm_rows(ev)))


def export_space_data(results_dir: str, path: str) -> None:
    json.dump(load_results(results_dir), open(path, "w"), indent=1)


if __name__ == "__main__":
    import sys
    print_tables(sys.argv[1] if len(sys.argv) > 1 else "results")
