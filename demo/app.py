"""Local live demo: the static report at /, an interactive CPU demo at /demo.

    pip install -r demo/requirements.txt gradio==6.33.0 && python demo/app.py   # open http://localhost:7860/demo

The demo attaches the released Qwen2.5-1.5B-Instruct checkpoint (ungated, runs on free CPU in
float32) to the frozen model. Each browser session gets its own empty memory.
"""
from __future__ import annotations

import os
import threading

import gradio as gr
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from transformers import AutoModelForCausalLM, AutoTokenizer

from onlineslotdam.inference import SlotMemory

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "space")   # the report files
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
CKPT = "jordanrburger/qwen2.5-1.5b-continual-memory"
PROFILES = {"Ternary-Spike (70%-silent ternary keys, LIF updates)": "ternary_spike",
            "Float-Delta (dense keys, one-shot updates)": "float_delta"}

torch.set_num_threads(max(1, os.cpu_count() or 1))
tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=torch.float32).eval()
WRAPPERS = {p: SlotMemory(model, tok, CKPT, seed=0, profile=p, device="cpu") for p in PROFILES.values()}
LOCK = threading.Lock()

EXAMPLE_FACTS = [("The home city of Mara Velt is", " Tokyo"), ("By profession, Liam Kor is a", " pilot"),
                 ("The name of Nora Sol's dog is", " Rusty")]
EXAMPLE_QUERIES = ["Everyone knows that Mara Velt comes from", "Ask Liam Kor about work: Liam Kor is a",
                   "Nora Sol calls the family dog", "Once upon a time, a little brown bear walked into the sunny"]


def fresh(profile_label):
    p = PROFILES[profile_label]
    src = WRAPPERS[p].mem
    m = type(src).__new__(type(src))
    m.__dict__.update(src.__dict__)
    n = 512   # slots per browser session
    for name in ("Ks0", "Ks", "Kr0", "Kr_cache", "V", "Res"):
        setattr(m, name, torch.zeros(n, getattr(src, name).shape[1]))
    m.t_slot = torch.zeros(n, dtype=torch.long)
    m.r_sum = torch.zeros_like(src.r_sum)
    m.m = m.writes = m.allocs = m.updates = m.skips = m.bg_skips = 0
    m.spike_calls = m.spike_coords = 0
    m._kr_dirty = False
    return {"profile": p, "mem": m, "pos": 0, "log": []}


def _run(state, fn):
    with LOCK:
        w = WRAPPERS[state["profile"]]
        saved_mem, saved_pos = w.mem, w._stream_pos
        w.mem, w._stream_pos = state["mem"], state["pos"]
        try:
            out = fn(w)
            state["pos"] = w._stream_pos
        finally:
            w.mem, w._stream_pos = saved_mem, saved_pos
    return out


def _slots_md(state):
    m = state["mem"]
    rows = "\n".join(f"| {i + 1} | {p!r} | {a!r} | {r} |" for i, (p, a, r) in enumerate(state["log"][-12:]))
    head = f"**{m.m} slot(s)** · {m.updates} update(s) · {m.bg_skips} write(s) refused as generic prose"
    return head + ("\n\n| # | Statement prefix | Answer | Result |\n| --- | --- | --- | --- |\n" + rows if rows else "")


def remember(prefix, answer, state):
    if not prefix.strip() or not answer.strip():
        return state, _slots_md(state), "Enter a statement prefix and an answer."
    answer = answer if answer.startswith(" ") else " " + answer
    before = (state["mem"].m, state["mem"].updates, state["mem"].bg_skips)
    _run(state, lambda w: w.remember(prefix.strip(), answer))
    m = state["mem"]
    if m.m > before[0]:
        res = "new slot"
    elif m.updates > before[1]:
        res = "updated a slot"
    elif m.bg_skips > before[2]:
        res = "refused (looks like generic prose)"
    else:
        res = "no change (below update threshold)"
    state["log"].append((prefix.strip(), answer, res))
    return state, _slots_md(state), f"Stored: {res}."


def ask(query, state):
    if not query.strip():
        return "Enter a question prefix."
    r = _run(state, lambda w: w.predict_next(query.strip()))
    gate = "open" if r["gate_open"] else "closed (no familiar subject)"
    return (f"| | Next token |\n| --- | --- |\n| Frozen model alone | `{r['base_token']!r}` |\n"
            f"| With memory | **`{r['edit_token']!r}`** |\n\nRead gate {gate} · familiarity {r['fam_s0']:.3f} · "
            f"KL to the frozen model {r['kl']:.4f}")


def load_examples(state):
    for p, a in EXAMPLE_FACTS:
        state, md, _ = remember(p, a, state)
    return state, md, "Stored three example facts."


def reset(profile_label):
    st = fresh(profile_label)
    return st, _slots_md(st), "Memory cleared."


with gr.Blocks(title="OnlineSlotDAM live demo") as demo:
    gr.Markdown(
        "# OnlineSlotDAM — live demo\n"
        "Write a fact into a plastic memory attached to a **frozen** Qwen2.5-1.5B-Instruct (one forward pass, no "
        "gradients), then ask with a paraphrase. The answer is the model's next token. Runs on CPU; each request "
        "takes a second or two. [Back to the report](/) · "
        "[Checkpoint](https://huggingface.co/jordanrburger/qwen2.5-1.5b-continual-memory)\n\n"
        "*Write the sentence up to the answer and give the answer separately. The memory was calibrated on short "
        "factual sentences about people (city, job, a named pet); it is a research prototype, not a knowledge base.*")
    profile = gr.Radio(list(PROFILES), value=list(PROFILES)[0], label="Memory variant")
    state = gr.State(fresh(list(PROFILES)[0]))
    with gr.Row():
        with gr.Column():
            prefix = gr.Textbox(label="Statement, up to the answer", value=EXAMPLE_FACTS[0][0])
            answer = gr.Textbox(label="Answer", value=EXAMPLE_FACTS[0][1].strip())
            with gr.Row():
                b_rem = gr.Button("Remember", variant="primary")
                b_ex = gr.Button("Load 3 example facts")
                b_reset = gr.Button("Clear memory")
            status = gr.Markdown()
            slots = gr.Markdown(_slots_md(fresh(list(PROFILES)[0])))
        with gr.Column():
            query = gr.Textbox(label="Question, up to the answer", value=EXAMPLE_QUERIES[0])
            gr.Examples([[q] for q in EXAMPLE_QUERIES], inputs=[query])
            b_ask = gr.Button("Predict next token", variant="primary")
            result = gr.Markdown()
    b_rem.click(remember, [prefix, answer, state], [state, slots, status])
    b_ex.click(load_examples, [state], [state, slots, status])
    b_reset.click(reset, [profile], [state, slots, status])
    profile.change(reset, [profile], [state, slots, status])
    b_ask.click(ask, [query, state], [result])
    query.submit(ask, [query, state], [result])

app = FastAPI()


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/data.js")
def data():
    return FileResponse(os.path.join(HERE, "data.js"), media_type="application/javascript")


app = gr.mount_gradio_app(app, demo, path="/demo")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
