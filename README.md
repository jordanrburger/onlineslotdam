# OnlineSlotDAM — a plastic fact memory for frozen small language models

OnlineSlotDAM attaches a one-slot-per-fact associative memory to a **frozen** language model.
A fact is written in a single forward pass with no gradient step, and is then recalled from
paraphrases the memory never saw. A ternary "spiking" variant stores 70%-silent `{-1, 0, +1}`
keys and values and updates them with per-coordinate leaky integrate-and-fire error spikes.

This repository is the reproducible harness behind two released checkpoints, plus a technical
write-up:

| | |
| --- | --- |
| Gemma 3 270M checkpoint | [jordanrburger/gemma3-270m-continual-memory](https://huggingface.co/jordanrburger/gemma3-270m-continual-memory) |
| Qwen2.5-1.5B-Instruct checkpoint | [jordanrburger/qwen2.5-1.5b-continual-memory](https://huggingface.co/jordanrburger/qwen2.5-1.5b-continual-memory) |
| Interactive report | [huggingface.co/spaces/jordanrburger/onlineslotdam-report](https://huggingface.co/spaces/jordanrburger/onlineslotdam-report) |
| Technical write-up | [docs/technical-report.md](docs/technical-report.md) |

**Headline (synthetic fact world, 5 fresh evaluation seeds, first answer token, top-1 over the whole vocabulary):**

| Backbone | Float memory | Ternary-Spike memory | Retention after 16k prose tokens | KL on unrelated prose |
| --- | ---: | ---: | ---: | ---: |
| Gemma 3 270M (base) | **86.7%** | **82.2%** | 99.8% / 99.5% | 0.0010 / 0.0002 |
| Qwen2.5-1.5B-Instruct | **73.5%** | **73.9%** | 98.4% / 97.9% | 0.0000 / 0.0000 |
| Gemma 3 1B-IT (boundary case) | 69.5% | 57.3% | 98.6% / 99.1% | 0.0003 / 0.0003 |

Read the [limits](#honest-limits) before quoting these: the world is synthetic and small, scoring
is first-token, the memory behaves like retrieval, and an exact-name retrieval oracle beats it on
static recall at 1.5B.

---

## Why

Small local models are frozen after training. The usual ways to teach them a new fact are a
gradient update (slow, interferes with old knowledge, needs a training loop on device) or putting
the fact in the prompt (costs context on every call, and small models read long contexts badly).
We wanted the smallest mechanism that lets a frozen model **keep learning facts as a stream
arrives**: write once, recall from a paraphrase, overwrite when the fact changes, ignore
everything else, and never disturb the model on text that has nothing to do with stored facts.

## How it works

The memory sits beside the model and only touches the residual stream after the last block.

```
prompt ──► frozen LM ──► residual at key layer ──► KeyNet ──► subject key s (320-d)
                    └──► residual at last layer  ──────────► relation key r (d_model, centred online)
memory read:   score_j = relu(s·Ks_j)^3 · relu(r·Kr_j)      softmax(200·score) over slots
               y = Σ w_j V_j                                 V_j = unit unembedding row of the answer
output:        h_last + α · y   if max_j relu(s0·Ks0_j) ≥ θ (subject familiarity gate)   else h_last
```

* **Subject key.** `KeyNet` is a 3-matrix causal attention pool (two 64-d projections and a
  320-d output) over whitened residuals at ~65% depth. It is trained once, on nine relations the
  evaluation never uses, so the same person in another sentence lands on the same key.
* **Relation key.** The raw last-layer residual, with no training at all. It is centred by a
  Bayesian running mean of the stored relation keys (`μ̂ = (8 μ₀ + Σ k) / (8 + m)`), which removes
  the shared direction that otherwise makes different relations of one person collide.
* **Writes.** A write either updates the best slot whose subject and relation similarities clear
  `τ_s`, `τ_r` (outside an 8-token refractory window) or allocates a new slot holding the
  answer's unembedding row.
* **Background habituation.** A new slot is refused if its subject key matches more than 0.2% of a
  bank of 2,048 generic-prose keys. This single filter is what keeps the model unchanged on
  unrelated text: without it, KL on prose rises by three orders of magnitude on Gemma 3 270M.
* **Ternary-Spike variant.** Keys and values keep only their top-k magnitudes as `{-1, 0, +1}/√k`
  (70% of coordinates silent, 16× smaller than float32 at 2 bits). Slot values are updated by
  `d_model` Sigma-Delta LIF neurons per slot: each coordinate integrates the error, fires a ±1
  spike past a threshold, and is reset by subtraction. In guard mode a single distracting
  statement rarely makes enough coordinates fire, so it decays instead of overwriting.

Every threshold is calibrated on a separate tuning world (seed 200, relations vehicle / drink /
teacher) and frozen before the evaluation worlds are generated.

## The test world

Each evaluation seed invents 240 people with three facts each (home city, job, dog's name): 720
facts written as one sentence after a TinyStories filler sentence, with one of seven statement
templates. The suites:

| Suite | What it measures |
| --- | --- |
| **T1** recall | Write all 720 facts once; query each on three **held-out** templates. `held-out (free)` = the first answer token is the top-1 over the whole vocabulary; `cons.` = top-1 among the 8 candidates (city/job) or every answer token right (names). |
| **T2** overwrite | Restate 120 city/job facts once with a new answer: new answer recalled / stale answer recalled / other facts intact. |
| **T2-noise** | Half get the new answer three times, half get one fake distractor: true update recalled / original kept despite the distractor. |
| **T3** retention | Stream 16k tokens of unrelated prose with a surprise-gated write rule; held-out recall afterwards. |
| **T4** neutrality | 20k tokens of unrelated prose read with the full memory attached: mean KL to the unedited model. |

## Results

All numbers are means over evaluation seeds 0–4 (KeyNet seed = world seed mod 3). Percentages.
These tables are printed from the JSONs in [`results/`](results) by `onlineslotdam table results`.

### Gemma 3 270M (base, float32)

| Arm | T1 ident | **T1 held-out (free)** | ± sd | T1 held-out (cons.) | T2 new / old / untouched | T2-noise new / keep | Silence | T3 retention | T4 KL mean / max |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| Float-Delta | 95.0 | **86.7** | 2.0 | 85.5 | 78.6 / 14.7 / 85.2 | 78.2 / 3.7 | 0.0 | 99.8 | 0.00100 / 0.00498 |
| Scalar-PESP | 90.3 | **82.1** | 1.3 | 81.1 | 78.5 / 12.9 / 80.5 | 74.3 / 73.2 | 72.8 | 99.6 | 0.00099 / 0.00494 |
| Spike-PESP | 90.3 | **82.2** | 1.1 | 82.3 | 72.8 / 14.6 / 80.9 | 73.4 / 73.9 | 96.2 | 99.5 | 0.00099 / 0.00494 |
| Ternary-Spike | 94.1 | **82.2** | 2.2 | 81.1 | 70.7 / 16.6 / 80.8 | 74.0 / 71.1 | 93.4 | 99.5 | 0.00021 / 0.00105 |
| FlyHash-Bin (1-bit keys) | 86.5 | **60.8** | 3.4 | 61.9 | 46.6 / 20.4 / 60.4 | 62.0 / 51.8 | 93.6 | 99.0 | 0.00000 / 0.00000 |

Removing the background filter leaves recall unchanged but raises T4 KL from 0.0011 to 1.41
(float memory, [`eval_gemma3-270m_float_v2.json`](results/gemma3-270m/eval_gemma3-270m_float_v2.json)).

### Qwen2.5-1.5B-Instruct (bfloat16)

| Arm | T1 ident | **T1 held-out (free)** | ± sd | T1 held-out (cons.) | T2 new / old / untouched | T2-noise new / keep | Silence | T3 retention | T4 KL mean / max |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| Float-Delta | 85.6 | **73.5** | 4.3 | 66.9 | 68.9 / 11.2 / 71.1 | 68.6 / 5.7 | 0.0 | 98.4 | 0.00000 / 0.00000 |
| Spike-PESP | 80.3 | **69.5** | 4.4 | 68.0 | 51.4 / 14.0 / 68.4 | 65.0 / 57.7 | 94.0 | 98.5 | 0.00000 / 0.00000 |
| Ternary-Spike | 87.2 | **73.9** | 4.9 | 71.4 | 62.2 / 8.2 / 73.9 | 75.3 / 68.0 | 92.7 | 97.9 | 0.00000 / 0.00000 |
| Ablation-NoBgFilter | 85.6 | **73.5** | 4.3 | 66.9 | 68.9 / 11.2 / 71.1 | 68.6 / 5.7 | 0.0 | 98.0 | 0.00000 / 0.00000 |

On Qwen the ternary code *helps*: the float relation keys carry a positive cross-relation bias
(mean cosine +0.145 between two relations of one person) that top-k ternarisation removes (−0.011).

### Gemma 3 1B-IT (bfloat16) — where ternary fails

| Arm | T1 ident | **T1 held-out (free)** | ± sd | T1 held-out (cons.) | T2 new / old / untouched | T2-noise new / keep | Silence | T3 retention | T4 KL mean / max |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| Float-Delta | 94.1 | **69.5** | 7.4 | 63.6 | 60.4 / 13.0 / 69.0 | 62.3 / 6.6 | 0.0 | 98.6 | 0.00027 / 0.00133 |
| Spike-PESP | 91.6 | **67.3** | 7.3 | 62.9 | 56.5 / 12.7 / 67.0 | 58.4 / 52.3 | 94.8 | 98.3 | 0.00029 / 0.00144 |
| Ternary-Spike | 86.4 | **57.3** | 8.0 | 57.2 | 50.3 / 9.6 / 56.7 | 54.7 / 43.1 | 95.1 | 99.1 | 0.00030 / 0.00149 |
| Ablation-NoBgFilter | 94.1 | **69.5** | 7.4 | 63.6 | 60.4 / 13.0 / 69.0 | 62.3 / 6.6 | 0.0 | 98.6 | 0.00027 / 0.00133 |

Here the KeyNet's paraphrase alignment starts lower (subject-key cosine 0.76 vs 0.82 on Qwen) and
the float relation keys already have no cross-relation bias to remove, so ternarising the keys
only costs signal: Ternary-Spike drops 12.2 points below the float memory. Continuous keys with
spiking updates (Spike-PESP) stay within 2.2 points. The spike *update* rule transfers; the
2-bit *key* code does not always.

### Against outside baselines (same worlds, same queries)

Gemma 3 270M:

| Method | T1 held-out (free) [min–max] | T1 held-out (cons.) | T2 new | T3 held-out | T4 KL | Prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base model, no context | 0.1 [0.0–0.2] | 8.5 | — | — | — | 10 |
| In-context, 720 clean facts | 7.6 [4.1–9.5] | 10.1 | 20.2 | — | 0.20855 | 9,327 |
| In-context, full statement stream | 7.9 [5.1–11.1] | 11.3 | 21.7 | — | 0.55704 | 18,382 |
| BM25 RAG (k=1) | 34.3 [30.6–40.0] | 43.7 | 24.5 | 28.1 | — | 34 |
| BM25 RAG (k=3) | 42.9 [31.9–48.7] | 61.6 | 36.1 | 39.1 | 0.27047 | 84 |
| BM25 RAG (k=3), score-gated | 42.9 [31.9–48.7] | 61.6 | — | — | 0.00025 | — |
| Exact-name RAG *(oracle name parser)* | 61.6 [53.3–71.0] | 84.7 | 47.3 | 61.6 | 0.00000 | 87 |
| Embedding RAG | *replication in progress* | | | | | |
| **OnlineSlotDAM Float-Delta** | **86.7** [83.8–89.0] | 85.5 | 78.6 | 86.5 | 0.00100 | ~10 |
| **OnlineSlotDAM Ternary-Spike** | **82.2** [79.1–84.4] | 81.1 | 70.7 | 81.9 | 0.00021 | ~10 |

Qwen2.5-1.5B-Instruct:

| Method | T1 held-out (free) [min–max] | T1 held-out (cons.) | T2 new | T3 held-out | T4 KL | Prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base model, no context | 0.1 [0.0–0.3] | 8.6 | — | — | — | 9 |
| In-context, 720 clean facts | 26.3 [18.8–33.5] | 26.5 | 27.7 | — | 0.27878 | 8,850 |
| In-context, full statement stream | 21.6 [16.3–26.2] | 24.6 | 25.4 | — | 0.67481 | 17,925 |
| BM25 RAG (k=1) | 39.9 [34.5–45.9] | 47.0 | 27.4 | 34.3 | — | 33 |
| BM25 RAG (k=3) | 62.3 [51.3–69.3] | 78.3 | 36.9 | 53.6 | 0.38946 | 81 |
| BM25 RAG (k=3), score-gated | 62.3 [51.3–69.3] | 78.3 | — | — | 0.00055 | — |
| **Exact-name RAG** *(oracle name parser)* | **77.4** [66.5–87.3] | **95.9** | 41.8 | **77.4** | 0.00000 | 84 |
| Embedding RAG | *replication in progress* | | | | | |
| OnlineSlotDAM Float-Delta | 73.5 [67.8–79.4] | 66.9 | **68.9** | 72.3 | 0.00000 | ~10 |
| OnlineSlotDAM Ternary-Spike | 73.9 [69.2–81.7] | 71.4 | 62.2 | 72.4 | 0.00000 | ~10 |

In-context prompting fails at both sizes (Gemma 3 270M attends locally on 15 of 18 layers, so
most of a 9k-token prompt is out of reach; Qwen reads it but still only reaches 21–26%). BM25
needs no name parser but retrieves the wrong person often. Given an oracle that pulls every
sentence containing the exact name, Qwen2.5-1.5B reads three retrieved sentences better than the
memory recalls them — see the limits below.

## Honest limits

* **Synthetic and small.** 240 invented people × 3 relations per world, one sentence per fact,
  templated questions. Eight closed answers for city and job, invented names for pets. Nothing
  here shows the memory works on natural text, open-domain facts or real user streams.
* **First-token scoring.** A fact counts as recalled when the first answer token is right. City
  and job answers are single tokens; multi-token pet names are scored on their first token
  (`free`) and on every token (`cons.`).
* **It behaves like retrieval, not like learning.** The memory adds a stored answer direction to
  the last residual when a stored subject and relation match. It does not compose facts, reason
  over them, or change what the model knows beyond that lookup.
* **Exact-name RAG beats it on static recall at 1.5B.** On Qwen2.5-1.5B, retrieving every
  statement that contains the exact name gives 77.4% free / 95.9% constrained recall versus 73.9%
  / 71.4% for Ternary-Spike. The memory keeps three advantages there: overwrites (68.9% vs 41.8%
  new-answer recall, because RAG leaves the old and new statement side by side), ~10 prompt tokens
  instead of ~84, and no name parser at all (parser-free BM25 drops to 62.3%).
* **Scale.** Recall falls from 86.7% (270M base) to 73.5% (1.5B instruct) and 69.5% (1B
  instruct) with the same recipe; the ternary key code fails outright on Gemma 3 1B-IT. We have
  not separated model size from instruction tuning.
* **Overwrites leave stale answers.** 8–17% of overwritten facts still return the old answer.
* **CPU speed.** The sparse codes save memory (16× for ternary keys) and are 93–96% event-sparse,
  but on a laptop CPU dense float32 BLAS is still faster than NumPy sparse ternary scoring.

## Reproduce

```bash
git clone https://github.com/jordanrburger/onlineslotdam && cd onlineslotdam
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

Gemma 3 models are gated on the Hugging Face Hub: accept the licence and `hf auth login` first.
TinyStories (validation split) is downloaded automatically; set `SLOTDAM_STORIES` to use a local
copy. Activation caches and KeyNet adapters go to `$SLOTDAM_HOME` (default
`~/.cache/onlineslotdam`; about 6 GB for Gemma 3 270M, 7–9 GB per 1–1.5B model).

```bash
onlineslotdam all       --model gemma3-270m --out runs   # caches, 3 KeyNets, tune on seed 200, eval seeds 0..4
onlineslotdam baselines --model gemma3-270m --out runs   # in-context, BM25 and exact-name RAG
onlineslotdam table runs                                 # same tables as above, from your own run
```

Or stage by stage: `cache`, `train-keys` (or `import-keys`), `tune`, `eval` (see `onlineslotdam --help`). Use
`--model qwen25-1.5b` or `--model gemma3-1b` for the other backbones. On an Apple M-series
laptop (MPS), the published 5-seed evaluations took 6–8 minutes after caching, KeyNet training
2.5–3.5 minutes per seed at 1–1.5B, and the baselines 36 minutes (270M) to 2.4 hours (1.5B).

**Quick check (one seed).** `bash scripts/smoke_gemma270m.sh` builds only the tuning world and
evaluation seed 0, gets one KeyNet, tunes on seed 200 and evaluates seed 0 (under an hour on a
laptop CPU, most of it building caches). Our own re-run of it, on CPU, against the published seed-0 values
([`results/smoke/`](results/smoke)):

| Gemma 3 270M, seed 0, held-out recall (free) | Float-Delta | Ternary-Spike | T4 KL |
| --- | ---: | ---: | ---: |
| Published (original study, MPS) | 89.0 | 84.4 | 0.00000 |
| `KEYS=import` — released KeyNet, CPU re-run | **89.0** | **84.4** | 0.00000 |
| `KEYS=train` — KeyNet retrained by this package, CPU re-run | 85.1 | 79.7 | 0.00000 |

With the released KeyNet the pipeline reproduces the published seed 0 exactly: every metric of
every arm (T1–T4) matches to four decimals, and the calibrated thresholds are identical. A KeyNet retrained with this package's recipe (subject loss only,
see provenance below) costs about 4–5 points on Gemma 3 270M. For the 1–1.5B models the package
*is* the original pipeline: re-evaluating Qwen2.5-1.5B seed 0 from the original caches, KeyNets
and calibration matches every published metric to four decimals.

**Use a released checkpoint.**

```bash
onlineslotdam demo --release gemma3-270m --profile ternary_spike
onlineslotdam demo --release qwen25-1.5b --profile float_delta
```

A browser demo (write a fact, ask with a paraphrase, watch the read gate) runs on CPU with the
ungated Qwen2.5-1.5B checkpoint: `pip install -r demo/requirements.txt gradio==6.33.0`, then
`python demo/app.py` and open <http://localhost:7860/demo>.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from onlineslotdam.inference import SlotMemory

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype="bfloat16")
mem = SlotMemory(model, tok, "jordanrburger/qwen2.5-1.5b-continual-memory", profile="ternary_spike")
mem.remember("The home city of Mara Velt is", " Tokyo")
print(mem.predict_next("Everyone knows that Mara Velt comes from"))   # edit_token: ' Tokyo'
```

### Where each number comes from

| Table | Produced by | Result file |
| --- | --- | --- |
| KeyNet geometry on the tuning world | `onlineslotdam train-keys` | `results/<model>/train_key_<model>.json` |
| Calibrated thresholds | `onlineslotdam tune` | `results/<model>/tuning_<model>.json` |
| Memory arms, T1–T4 | `onlineslotdam eval` | `results/<model>/eval_<model>.json` |
| Outside baselines | `onlineslotdam baselines` | `results/<model>/baselines_<model>.json` |

**Provenance of the Gemma 3 270M tables.** The Qwen and Gemma 3 1B results were produced by the
pipeline in this repository. The Gemma 3 270M results came from the study that first developed
the memory on that model, using the same world generator, memory, tuning protocol and scoring, but
a different KeyNet recipe: a joint subject + relation + key contrastive loss over 800 people,
where this package trains the subject loss alone over 600 people, as for the larger models. The
270M study also used a finer calibration grid, which this package keeps for `gemma3-270m`
(`pipeline.GRIDS`). The released Gemma 3 270M checkpoint carries that earlier KeyNet;
`onlineslotdam import-keys --model gemma3-270m` puts it in the workspace instead of training, and
`SlotMemory` loads it unchanged. The smoke test above shows what each choice gives on seed 0.

## Repository layout

```
onlineslotdam/
  world.py      synthetic fact worlds (evaluation, tuning, key training) from TinyStories filler
  models.py     backbone registry (layers, dtypes, ternary widths, pinned revisions)
  cache.py      residual-stream caches, whitening
  keynet.py     subject-key network: model, training, projection
  memory.py     OnlineSlotDAM (float / ternary keys, delta / LIF-spike / scalar updates)
  scoring.py    frozen readout and the T1–T4 suites
  pipeline.py   calibration on seed 200 and evaluation on seeds 0..4
  baselines.py  in-context, BM25 and exact-name RAG on the same worlds
  inference.py  SlotMemory: attach a released checkpoint to a live model
  report.py     tables from result JSONs
results/        the result JSONs behind every table above
docs/           technical write-up
space/          the Hugging Face Space (static report: index.html + data.js)
demo/           local live demo (Gradio): the report at / and write/ask at /demo
```

## Citation

```bibtex
@software{onlineslotdam2026,
  title  = {OnlineSlotDAM: a one-slot-per-fact plastic memory for frozen small language models},
  year   = {2026},
  url    = {https://github.com/jordanrburger/onlineslotdam}
}
```

MIT licence.
