"""Command line: world generation -> key training -> calibration -> evaluation -> baselines.

    onlineslotdam cache       --model gemma3-270m            # activation caches (seed 200, seeds 0..4, key world)
    onlineslotdam train-keys  --model gemma3-270m            # three KeyNets on the key-training world
    onlineslotdam import-keys --model gemma3-270m            # ...or use the KeyNets of the released checkpoint
    onlineslotdam tune        --model gemma3-270m            # calibrate on seed 200 only
    onlineslotdam eval        --model gemma3-270m            # four arms on seeds 0..4
    onlineslotdam baselines   --model gemma3-270m            # in-context, BM25 and exact-name RAG
    onlineslotdam all         --model gemma3-270m            # cache + train-keys + tune + eval
    onlineslotdam demo        --release qwen25-1.5b          # live demo with the released checkpoint
    onlineslotdam table       results/                       # print the results tables from JSON

Caches and adapters go to $SLOTDAM_HOME (default ~/.cache/onlineslotdam); result JSONs to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from . import world as W
from .models import MODELS, get_spec, load_model_and_tok, pick_device


def _seeds(s: str):
    return tuple(int(x) for x in s.split(",") if x != "")


def cmd_cache(a):
    spec = get_spec(a.model)
    dev = pick_device()
    print(f"caching {spec.hf_id}@{spec.revision[:8]} on {dev}", flush=True)
    from .cache import build_all
    tok, model = load_model_and_tok(spec, dev)
    build_all(spec, model, tok, dev, W.load_stories(), seeds=_seeds(a.seeds), log=lambda m: print(m, flush=True))


def cmd_train_keys(a):
    from .keynet import train_keynet
    spec = get_spec(a.model)
    out = {"model": spec.tag, "steps": a.steps, "seeds": {}}
    for s in _seeds(a.key_seeds):
        out["seeds"][str(s)] = train_keynet(spec, s, steps=a.steps, log=lambda m: print(m, flush=True))
        print(json.dumps({s: out["seeds"][str(s)]}), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"train_key_{spec.tag}.json"), "w"), indent=2)


def cmd_import_keys(a):
    from .inference import RELEASES
    from .keynet import import_released
    spec = get_spec(a.model)
    if spec.tag not in RELEASES:
        raise SystemExit(f"no released checkpoint for {spec.tag}")
    for p in import_released(spec, RELEASES[spec.tag]["repo"], seeds=_seeds(a.key_seeds)):
        print("imported", p, flush=True)


def cmd_tune(a):
    from .pipeline import tune
    tune(get_spec(a.model), key_seeds=_seeds(a.key_seeds), out_dir=a.out, log=lambda m: print(m, flush=True))


def cmd_eval(a):
    from .pipeline import evaluate
    out = evaluate(get_spec(a.model), seeds=_seeds(a.seeds), out_dir=a.out, log=lambda m: print(m, flush=True))
    from .report import print_eval
    print_eval(out)


def cmd_baselines(a):
    from .baselines import run_baselines
    run_baselines(get_spec(a.model), seeds=_seeds(a.seeds), out_dir=a.out, timing=not a.no_timing,
                  log=lambda m: print(m, flush=True))


def cmd_all(a):
    t0 = time.time()
    cmd_cache(a)
    cmd_train_keys(a)
    cmd_tune(a)
    cmd_eval(a)
    print(f"all stages done in {time.time() - t0:.0f}s", flush=True)


def cmd_demo(a):
    from .inference import demo
    demo(a.release, profile=a.profile, seed=a.key_seed)


def cmd_table(a):
    from .report import print_tables
    print_tables(a.results)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="onlineslotdam", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, model=True, seeds=False, keys=False):
        p = sub.add_parser(name)
        if model:
            p.add_argument("--model", required=True, choices=sorted(MODELS))
            p.add_argument("--out", default="runs", help="directory for result JSONs")
        if seeds:
            p.add_argument("--seeds", default="0,1,2,3,4", help="evaluation world seeds, comma separated")
        if keys:
            p.add_argument("--key-seeds", default="0,1,2", help="KeyNet seeds, comma separated")
            p.add_argument("--steps", type=int, default=1500)
        p.set_defaults(fn=fn)
        return p

    add("cache", cmd_cache, seeds=True)
    add("train-keys", cmd_train_keys, keys=True)
    add("import-keys", cmd_import_keys, keys=True)
    add("tune", cmd_tune, keys=True)
    add("eval", cmd_eval, seeds=True)
    add("baselines", cmd_baselines, seeds=True).add_argument("--no-timing", action="store_true")
    add("all", cmd_all, seeds=True, keys=True)
    d = add("demo", cmd_demo, model=False)
    d.add_argument("--release", default="gemma3-270m", choices=("gemma3-270m", "qwen25-1.5b"))
    d.add_argument("--profile", default=None)
    d.add_argument("--key-seed", type=int, default=0)
    t = add("table", cmd_table, model=False)
    t.add_argument("results", nargs="?", default="results")
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
