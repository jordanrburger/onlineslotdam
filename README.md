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

## Main result: a negative one

**Scored on exact match of the generated answer, the memory loses to embedding retrieval with
latest-value dedup.** In a pre-registered comparison on Qwen2.5-1.5B-Instruct with worlds of 1,002
and 5,001 facts, a sentence-encoder retriever that keeps only the newest statement per person and
relation gives the corrected answer 6.5 points more often at 1k facts (74.4% vs 67.9%) and 5.9
points more often at 5k (68.7% vs 62.8%). It is ahead in 9 of 10 seeds
([details](#against-embedding-retrieval-with-latest-value-dedup-qwen25-15b-generated-text)).
On static facts at the same model size, plain retrieval also wins: when each method only has to
rank the right answer among the candidates, gated BM25 top-3 beats the memory by about 20 points
(87.2% vs 66.9%).

The memory holds up only in narrower cases:

* **Tiny models.** Gemma 3 270M barely uses facts placed in its prompt (all 720 statements in
  context give 8% recall). There the memory beats every prompt-based method on first-token recall.
  Its constrained lead over gated BM25 (+7.9) is not significant.
* **Against gated recency.** A retriever that returns three statements in order, with an
  instruction that the later one is correct, trails the memory by 23–41 points on corrections.
* **Prompt length.** The memory adds no tokens to the prompt; retrieval adds 12–56 per question.

Its one apparent win on generated text, a 12.4-point lead on hard paraphrases at 1k facts, comes
from the damage gate on the retrieval arm, not from the memory: against the same retriever
without the gate, the memory is 13.6 points behind. No part of the mechanism is new (see
[limits](#honest-limits)); what this repository adds is the measured comparison.

**Recall on the synthetic world (5 fresh evaluation seeds; first-token recall — the first answer token is top-1 over the whole vocabulary — not exact match of the generated answer):**

| Backbone | Float memory | Ternary-Spike memory | Retention after 16k prose tokens | KL on unrelated prose, before the prose stream |
| --- | ---: | ---: | ---: | ---: |
| Gemma 3 270M (base) | **86.7%** | **82.2%** | 99.8% / 99.5% | 0.0010 / 0.0002 |
| Qwen2.5-1.5B-Instruct | **73.5%** | **73.9%** | 98.4% / 97.9% | 0.0000 / 0.0000 |
| Gemma 3 1B-IT (boundary case) | 69.5% | 57.3% | 98.6% / 99.1% | 0.0003 / 0.0003 |

Read the [limits](#honest-limits) before quoting these: the world is synthetic and small, writes
are supervised, scoring is first-token, and the memory behaves like retrieval. The scoring rule
matters: on free first-token recall the memory beats every prompt-based baseline on Gemma 3 270M
and ties BM25 at 1.5B, but when each method only has to rank the right answer among the candidates
(constrained), BM25 beats it by 16–20 points at 1.5B and an exact-name oracle beats it on both
models.

**Corrections.** The memory beats retrieval that keeps every version of a fact. Against
newest-first retrieval the edge survives on Gemma 3 270M but not on Qwen2.5-1.5B, and latest-value
dedup beats it (above).

**Neutrality and locality.** The near-zero KL in the table holds only before any prose is streamed
in. After the 16k-token stream, unrelated prose shows KL 0.11–0.57. The read gate also opens on
97–99% of questions about a stored person's unstored relations, and then often answers with a
stored value.

> **Known limitation: multi-token answers.** Every recall number in the headline and in the result
> tables below is a first-token score. When the generated text is scored instead, the memory gets
> the first token of a multi-token invented name right 76–85% of the time but the whole generated
> name only 16–18% of the time: the published read adds the stored answer direction at every
> decoded position, which repeats or garbles the rest of the name. Reading the memory only at the
> first position does not fix it (the model then invents the rest). Single-token answers (city,
> job) are unaffected. Follow-up chain copying fixes multi-token recall at the cost of larger
> relation leaks and prose damage ([addendum](#follow-up-addendum-f8f10-multi-token-answers-and-relation-gating));
> seven follow-up gates (F11–F12f) did not stop those leaks once the question wording changed
> ([addendum](#follow-up-addendum-f11f12f-read-time-gates-across-phrasings)); rely on the memory only for single-token answers.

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
  bank of 2,048 generic-prose keys. Without it, KL on prose rises by three orders of magnitude on
  Gemma 3 270M. It limits the damage but does not prevent it: the prose writes it lets through
  during a 16k-token stream raise KL on unrelated prose to 0.11–0.57.
* **Ternary-Spike variant.** Keys and values keep only their top-k magnitudes as `{-1, 0, +1}/√k`
  (70% of coordinates silent, 16× smaller than float32 at 2 bits). Slot values are updated by
  `d_model` Sigma-Delta LIF neurons per slot: each coordinate integrates the error, fires a ±1
  spike past a threshold, and is reset by subtraction. In guard mode a single distracting
  statement rarely makes enough coordinates fire, so it decays instead of overwriting. The guard
  counts repeats rather than judging content: a distractor repeated three times gets through too.

Every threshold is calibrated on a separate tuning world (seed 200, relations vehicle / drink /
teacher) and frozen before the evaluation worlds are generated.

## The test world

Each evaluation seed invents 240 people with three facts each (home city, job, dog's name): 720
facts written as one sentence after a TinyStories filler sentence, with one of seven statement
templates. The suites:

| Suite | What it measures |
| --- | --- |
| **T1** recall | Write all 720 facts once; query each on three **held-out** templates. `held-out (free)` = the first answer token is the top-1 over the whole vocabulary; `cons.` = top-1 among the 8 candidates (city/job) or every answer token top-1 under teacher forcing (names). Neither is generated-text accuracy. |
| **T2** overwrite | Restate 120 city/job facts once with a new answer: new answer recalled / stale answer recalled / other facts intact. |
| **T2-noise** | Half get the new answer three times, half get one fake distractor: true update recalled / original kept despite the distractor. |
| **T3** retention | Stream 16k tokens of unrelated prose with a surprise-gated write rule; held-out recall afterwards. |
| **T4** neutrality | 20k tokens of unrelated prose read with the full memory attached: mean KL to the unedited model. |

## Results

All numbers are means over evaluation seeds 0–4 (KeyNet seed = world seed mod 3). Percentages.
These tables are printed from the JSONs in [`results/`](results) by `onlineslotdam table results`.
**Every recall column here (T1, T2, T2-noise, T3) is a first-token score**, `free` or `cons.` as
defined above, not exact match of generated text; see the
[multi-token limitation](#honest-limits).

### Gemma 3 270M (base, float32)

| Arm | T1 ident | **T1 held-out (free)** | ± sd | T1 held-out (cons.) | T2 new / old / untouched | T2-noise new / keep | Silence | T3 retention | T4 KL mean / max |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| Float-Delta | 95.0 | **86.7** | 2.0 | 85.5 | 78.6 / 14.7 / 85.2 | 78.2 / 3.7 | 0.0 | 99.8 | 0.00100 / 0.00498 |
| Scalar-PESP | 90.3 | **82.1** | 1.3 | 81.1 | 78.5 / 12.9 / 80.5 | 74.3 / 73.2 | 72.8 | 99.6 | 0.00099 / 0.00494 |
| Spike-PESP | 90.3 | **82.2** | 1.1 | 82.3 | 72.8 / 14.6 / 80.9 | 73.4 / 73.9 | 96.2 | 99.5 | 0.00099 / 0.00494 |
| Ternary-Spike | 94.1 | **82.2** | 2.2 | 81.1 | 70.7 / 16.6 / 80.8 | 74.0 / 71.1 | 93.4 | 99.5 | 0.00021 / 0.00105 |
| FlyHash-Bin (1-bit keys) | 86.5 | **60.8** | 3.4 | 61.9 | 46.6 / 20.4 / 60.4 | 62.0 / 51.8 | 93.6 | 99.0 | 0.00000 / 0.00000 |

Scalar-PESP is the non-spiking control: one leaky integrator over the error vector instead of
per-coordinate spikes. It resists distractors as well as Spike-PESP. In a follow-up, so does a
delta rule given the same guarded path, on both Gemma models. The guard works by counting repeats:
with one true restatement only 1–10% of updates land, and three repeats of a distractor corrupt
57–81% of facts.

In an earlier run on the same model and seeds, removing the background filter left recall
unchanged but raised T4 KL from 0.0011 to 1.41
([`eval_gemma3-270m_float_v2.json`](results/gemma3-270m/eval_gemma3-270m_float_v2.json)). In the
packaged pipeline the gate never opens on the T4 prose, which is measured before the T3 stream, so
the `Ablation-NoBgFilter` rows below match Float-Delta everywhere except T3. See the limits.

### Qwen2.5-1.5B-Instruct (bfloat16)

| Arm | T1 ident | **T1 held-out (free)** | ± sd | T1 held-out (cons.) | T2 new / old / untouched | T2-noise new / keep | Silence | T3 retention | T4 KL mean / max |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| Float-Delta | 85.6 | **73.5** | 4.3 | 66.9 | 68.9 / 11.2 / 71.1 | 68.6 / 5.7 | 0.0 | 98.4 | 0.00000 / 0.00000 |
| Spike-PESP | 80.3 | **69.5** | 4.4 | 68.0 | 51.4 / 14.0 / 68.4 | 65.0 / 57.7 | 94.0 | 98.5 | 0.00000 / 0.00000 |
| Ternary-Spike | 87.2 | **73.9** | 4.9 | 71.4 | 62.2 / 8.2 / 73.9 | 75.3 / 68.0 | 92.7 | 97.9 | 0.00000 / 0.00000 |
| Ablation-NoBgFilter | 85.6 | **73.5** | 4.3 | 66.9 | 68.9 / 11.2 / 71.1 | 68.6 / 5.7 | 0.0 | 98.0 | 0.00000 / 0.00000 |

On Qwen the ternary code costs nothing: the float relation keys carry a positive cross-relation
bias (mean cosine +0.145 between two relations of one person) that top-k ternarisation removes
(−0.011). The 0.4-point edge over float is within seed noise (per-seed −2.6 to +2.4).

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
spiking updates (Spike-PESP) trail float by 2.2 points here, 4.0 on Qwen and 4.5 on Gemma 3 270M.
The 2-bit *key* code's cost depends on the model.

### Against outside baselines (same worlds, same queries)

From a pre-registered comparison in which every arm, the memory included, goes through one scorer;
retrieval indexes single sentences, and every gated arm is tuned on the seed-200 world to stay under
the same damage budget on unrelated prose (T4 KL ≤ 0.003). Result files: [`results/f4c2/`](results/f4c2).
"Added prompt tokens" counts context put in front of the question; the memory adds none.

All recall columns in these two tables are first-token scores. The pre-registered verdicts use free recall. The "cons." column (rank the right answer among the
candidates) tells a different story, because the memory adds the answer's output direction exactly
at the scored position, which free scoring rewards; see the bullets after the tables.

**Gemma 3 270M** — pre-registered verdict: **memory wins** on free recall (+27.7 points over gated
BM25 top-3, 5 of 5 seeds, p = 0.0003, at matched damage). On constrained recall the lead shrinks to
+7.9, which is not significant (Holm p = 0.48), and the exact-name oracle beats it (86.7 vs 85.5).

| Method | T1 held-out (free) [min–max] | T1 held-out (cons.) | T2 new / old | T3 held-out | T4 KL | Added prompt tokens |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| Base model, no context | 0.1 [0.0–0.2] | 8.5 | 0.0 / 0.1 | 0.1 | 0.0000 | 0 |
| In-context, all 720 statements | 7.9 [5.1–11.1] | 11.3 | 21.7 / 8.2 | — | 0.5309 | 18,372 |
| BM25 RAG (k=1) | 42.4 [33.2–49.4] | 53.8 | 20.3 / 29.5 | 43.5 | 0.1574 | 12 |
| BM25 RAG (k=3) | 60.6 [55.3–70.6] | 79.3 | 41.3 / 27.2 | 61.4 | 0.2900 | 38 |
| BM25 RAG (k=3), score-gated | 58.9 [51.3–70.6] | 77.6 | 41.3 / 27.2 | 60.7 | 0.0003 | 36 |
| Dense RAG on the model's own states (k=3) | 26.4 [16.7–30.3] | 37.2 | 27.2 / 17.7 | 26.3 | 0.2766 | 37 |
| Exact-name RAG (name oracle) | 66.6 [59.7–77.4] | 86.7 | 50.4 / 22.8 | 66.6 | 0.0000 | 39 |
| **OnlineSlotDAM Float-Delta** | **86.7** [83.7–89.0] | 85.5 | 78.6 / 14.7 | 86.5 | 0.0010 | 0 |
| **OnlineSlotDAM Ternary-Spike** | **82.2** [79.1–84.4] | 81.1 | 70.7 / 16.6 | 81.9 | 0.0002 | 0 |

**Qwen2.5-1.5B-Instruct** — **on constrained recall the memory loses to gated BM25 top-3 by 20.3
points** (87.2 vs 66.9 float; 15.8 points against the ternary memory's 71.4), and the exact-name
oracle reaches 97.0. The pre-registered verdict uses free recall and is **inconclusive**: gated
BM25 ties the memory (74.6 vs 73.5, p = 0.58; per-seed memory minus BM25 −13.0, +1.2, −7.8,
+15.7, −1.2) and the exact-name oracle beats it. On corrections the float memory leads BM25 by 31
points and the oracle by 19, but these arms keep every version of a fact; dedup reverses this
(next section).

| Method | T1 held-out (free) [min–max] | T1 held-out (cons.) | T2 new / old | T3 held-out | T4 KL | Added prompt tokens |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| Base model, no context | 0.1 [0.0–0.3] | 8.5 | 0.3 / 0.2 | 0.1 | 0.0000 | 0 |
| In-context, all 720 statements | 21.7 [17.0–26.1] | 25.1 | 26.1 / 9.6 | — | 0.6707 | 17,917 |
| BM25 RAG (k=1) | 51.6 [43.5–57.6] | 59.1 | 22.3 / 34.7 | 52.9 | 0.2799 | 13 |
| BM25 RAG (k=3) | 77.3 [72.0–87.3] | 90.0 | 37.6 / 41.0 | 75.0 | 0.3704 | 36 |
| BM25 RAG (k=3), score-gated | 74.6 [63.7–87.3] | 87.2 | 37.6 / 41.0 | 73.6 | 0.0011 | 35 |
| Dense RAG on the model's own states (k=3) | 24.7 [17.5–31.7] | 31.1 | 21.9 / 20.6 | 24.6 | 0.3145 | 36 |
| Exact-name RAG (name oracle) | 83.3 [73.2–94.7] | 97.0 | 49.9 / 27.8 | 83.3 | 0.0000 | 38 |
| Embedding RAG (sentence encoder) | see [below](#against-embedding-retrieval-with-latest-value-dedup-qwen25-15b-generated-text) (larger worlds, generated-text scoring) | | | | | |
| **OnlineSlotDAM Float-Delta** | **73.5** [67.8–79.4] | 66.9 | 68.9 / 11.2 | 72.3 | 0.0000 | 0 |
| **OnlineSlotDAM Ternary-Spike** | **73.9** [69.2–81.7] | 71.4 | 62.2 / 8.2 | 72.4 | 0.0000 | 0 |

What this says about where the memory is useful:

* **Tiny models (≈ 270M):** on free recall the memory beats every prompt-based method, the name
  oracle included; a 270M model barely uses what is in its prompt (all 720 statements in context
  give 8%). On constrained recall the gap narrows to +7.9 over BM25 (not significant) and the oracle edges ahead,
  so much of the free-recall lead comes from retrieved text that lets the model rank the right
  answer without putting it first.
* **Small instruct models (≈ 1.5B), static facts:** plain retrieval is enough, and better on
  constrained recall. BM25 top-3 ties the memory on free recall and beats it by 16–20 points
  constrained; exact-name lookup reaches 83.3% free and 97.0% constrained, at about 36 extra prompt
  tokens per question.
* **When facts change:** after one correction, retrieval puts the old and the new
  statement side by side and Qwen still answers the old one 41% of the time with BM25. The memory
  updates the slot: 69% new-answer recall against 38% for BM25 and 50% for the oracle, with 8–11%
  stale. These retrieval arms have no newest-first or dedup rule. A follow-up added such rules on
  the same worlds ([`results/f7/`](results/f7)):
  * **Gemma 3 270M:** the memory still beats every newest-first arm that needs no labels, by
    16–43 points (Holm p < 0.05).
  * **Qwen2.5-1.5B:** exact-name retrieval of the newest statement ties it (−4.0, p = 0.81).
  * **Supersede oracle:** against retrieval that drops superseded statements using the world's
    labels, the memory is +6.7 (Gemma 3 270M) and −7.3 (Qwen2.5-1.5B), neither significant.
  * **Caveats on the comparison arms:** keeping only the newest statement per name discards most
    of a person's other facts (16.5–24.2% untouched-fact recall). A "prefer the latest"
    instruction helps neither model.

  The next section finds the same with a sentence encoder.
* **Dense retrieval from the frozen model's own hidden states does not work** (25%). A trained
  sentence encoder does far better; see the next section.

### Against embedding retrieval with latest-value dedup (Qwen2.5-1.5B, generated text)

A second pre-registered study asks whether the correction edge survives a retriever that also
drops stale facts, the common production default. Setup:

* **Worlds:** the same kind of synthetic world, larger: 334 and 1,667 people (1,002 and 5,001
  facts, "1k" and "5k"); 25% of people get one correction to city and job.
* **Model and seeds:** Qwen2.5-1.5B-Instruct; tuned on seed 200 at 1k, scored on seeds 0–4. The
  5k worlds reuse the 1k tuning unchanged.
* **Questions:** every sampled fact is asked once with a held-out template (`held`) and once
  with a hard paraphrase (`hard`) that shares no content word with any template of its relation.
* **Retrieval:** a bge-base sentence encoder with its query instruction; the top sentence is
  prepended to the question.
* **Scoring:** **exact match of the generated text** for every arm.
* **Damage gates:** as above, each `gated` arm has a top-score gate tuned to T4 KL ≤ 0.003.

The latest-value dedup arm keeps only the newest statement per (person, relation), using the
world generator's labels. A system keyed on subject and relation can do the same. Result files are in
[`results/f4d/`](results/f4d).

**Pre-registered verdict: memory loses at both scales.** On corrections, gated embedding retrieval
with latest-value dedup beats the memory by 6.5 points at 1k and 5.9 at 5k; the memory is behind
in 9 of 10 seeds.

5-seed means, %, generated-text exact match:

| Method | 1k held | 1k hard | 1k T2 new / old | 5k held | 5k hard | 5k T2 new / old | T4 KL 1k / 5k | Added prompt tokens |
| --- | ---: | ---: | :---: | ---: | ---: | :---: | :---: | ---: |
| Base model, no context | 0.1 | 1.2 | 0.4 / 0.1 | 0.2 | 1.0 | 0.3 / 0.4 | 0 / 0 | 0 |
| Exact-name RAG (name oracle) | 85.8 | 63.6 | 51.2 / 32.0 | 85.2 | 65.9 | 54.5 / 27.4 | 0 / 0 | 38 |
| BM25 RAG (k=3), gated | 79.0 | 32.8 | 35.5 / 47.5 | 78.0 | 44.8 | 36.4 / 44.3 | 0.0035 / 0.0177 | 35 |
| Embedding RAG (k=1) | 77.6 | 57.2 | 42.3 / 41.4 | 70.0 | 56.1 | 38.3 / 41.0 | 0.274 / 0.280 | 13 |
| Embedding RAG + latest-value dedup | 77.6 | 57.2 | 74.4 / 0.1 | 70.0 | 56.1 | 68.7 / 0.5 | 0.274 / 0.280 | 13 |
| **Embedding RAG + latest-value dedup, gated** | 74.7 | 31.1 | **74.4** / 0.1 | 68.6 | 46.4 | **68.7** / 0.5 | 0.0021 / 0.0128 | 12–13 |
| Embedding RAG (k=3) + "most recent wins" instruction, gated | 51.4 | 20.6 | 26.5 / 29.0 | 59.9 | 28.7 | 39.9 / 35.4 | 0 / 0 | 48–56 |
| **OnlineSlotDAM Float-Delta** | 49.8 | 43.5 | 67.9 / 9.2 | 47.3 | 44.5 | 62.8 / 10.3 | 0 / 0 | 0 |

* **Corrections: dedup wins.** 74.4 vs 67.9 at 1k and 68.7 vs 62.8 at 5k. The memory still gives
  the old answer for 9–10% of corrected facts; dedup gives it for 0.1–0.5%. The damage gate
  passes every correction question, so the gated and ungated dedup arms score the same here.
* **The 1k hard-paraphrase lead is the gate's doing, not the memory's.** The memory is 12.4 points
  ahead of the *gated* dedup arm on hard paraphrases at 1k (43.5 vs 31.1), because that gate blocks
  many questions that share few words with the stored sentence. Against the same retriever
  without the gate the memory is 13.6 points behind (43.5 vs 57.2). At 5k the gated difference is
  −1.9.
* **Against a plain "most recent wins" instruction the memory wins.** This arm needs no labels:
  it retrieves three sentences in chronological order with an instruction that the later
  statement is correct. The memory leads it by 41.3 / 22.9 points on corrections (1k / 5k) and
  by 22.9 / 15.8 on hard paraphrases.
* **Plain recall: the memory is 21–25 points behind**, mostly because of the multi-token
  limitation. At 1k the memory's generated-text recall on held questions is 46 / 87 / 17% for city /
  job / dog's name, while its first-token recall on dog's names is 85%.
* **What the memory keeps:** no added prompt tokens and nothing to index at query time. It also
  shows no measured damage on unrelated prose without any gate (KL 0.0000), but only before any
  prose is streamed in. After a 16k-token prose stream, KL on unrelated prose is 0.11–0.57 (see
  the limits).
* **Damage at 5k.** The gates tuned at 1k overshoot the budget at 5k (0.0128 for the dedup arm).
  That favours retrieval on recall, but not on corrections, where the gate passes every question.

Both pre-registered harnesses are in the package: `onlineslotdam f4c` produces the first-token
baseline tables above and `onlineslotdam f4d` the generated-text comparison
([Reproduce](#reproduce)). The older `onlineslotdam baselines` command is a simpler harness
(whole stored strings as documents, no damage-matched gates); it gives lower BM25 and exact-name
numbers (e.g. 62.3% for BM25 top-3 on Qwen) and is kept for reference.

### Follow-up addendum (F8–F10): multi-token answers and relation gating

Three pre-registered follow-up studies on Qwen2.5-1.5B-Instruct (1k-fact worlds, generated-text exact match, seeds 0–4 on mac2) tested multi-token decoding fixes and relation-scoped gating:

- **F8 — Multi-token answers fixed (`chain_bias`), leaks amplified:** Locking the step-0 slot's stored token chain and adding a logit bias (`b = 32`) on the next stored token lifts invented dog-name EM from **12.6% to 67.4%** (matching **67.5%** first-token accuracy, gap closure **1.00**, Holm `p < 1e-4`), raising static recall to `73.6%` held / `57.9%` hard and corrections (`T2 new`) to `69.8%` with `T4 KL = 0` before streaming. However, because the subject-only gate opens on `98.4–98.5%` of unstored-relation probes for stored people, fluent chain copying pushes unstored-relation leaks from **46.1% / 30.1%** (floor) up to **57.3% (closed)** and **81.1% (name)**, with **T4 KL after T3 = 0.368**.
- **F9 — Trained relation key (`cb_rk`) fixes closed-relation leaks but not name leaks:** Gating step-0 chain locks with a cosine threshold on a trained linear relation key (`1536 → 128`, trained on 3 stored + 14 other relation types disjoint from all 9 probe relations) cuts closed-relation leaks from **57.3% to 6.8%** (tying gated embedding retrieval at `7.3%` and BM25 at `8.0%`) while preserving recall (**73.4%** held, **55.4%** hard, **69.4%** `T2 new`, dog EM **85.0% / 42.3%**). However, **name-relation leaks stay at 68.3%** (`sister 73%`, `teacher 71%`, `nickname 61%`, vs `20.0%` embedding / `23.9%` BM25) and **T4 KL after T3** halves to **0.184** (still `~60×` above the `0.003` budget), yielding a pre-registered **FAIL**.
- **F10 — Exact relation tags hit a representation wall (stopped at tuning world 200):** Requiring an exact nearest-prototype tag match between question and slot rejects `29%` of stored held questions on world 200 and drops hard recall beyond the margin (`55.5% → 52.3%`), leaving no admissible setting (`cb_tag` collapses to `chain_bias`). Across worlds 0–4, **82.3%** of unseen name probes (`sister 97.2%`, `teacher 78.2%`, `nickname 71.4%`) map onto the `pet` prototype and `19%` of dog-name slots are mis-tagged — showing the residual-stream key itself cannot separate unseen name relations.

### Follow-up addendum (F11–F12f): read-time gates across phrasings

Seven more pre-registered studies (same model and 1k-fact worlds, generated-text exact match) tried to stop the unstored-relation leaks that F8–F9 left open without giving up recall. Each had to keep name and closed-relation leaks at or below the no-memory floor, keep T1 held, T1 hard and T2 new within 3 pts of `chain_bias`, and keep T4 KL ≤ 0.003 before the prose stream; from F12d on, the gate also had to hold on question phrasings never seen in tuning, written blind.

- **F11 — storage-side "sleep" unlearning (FAIL at tuning world 200):** An offline phase reshaped each slot's stored relation code. The codes moved (mean dog-slot drift down to cos −0.46), but the dog-vs-name separation never beat AUC 0.748, and every setting leaked names at **70.0–83.0%** against the no-memory floor's **31.3%**.
- **F12 — surface-form relation gate (FAIL, closed at world 200):** Gating on a relation signal taken from the question's wording still leaked names at **65.0–77.7%** against a floor of **29.3%**.
- **F12b — relation-dispatched gate (FAIL by 0.03 pts):** A label-free dispatcher sends each winning slot to the nearest of 17 relation prototypes; dog-name slots are then thresholded on the surface-form score and all others on the F9 relation key. On scoring worlds 0–4 this cut the name leak from **80.1% to 11.1%** (floor 29.5%) and the closed leak from **57.0% to 0.5%**, the first gate in the line to meet the leak levels, but T1 hard recall fell **3.03** pts against a 3.0 limit, almost all in dog names.
- **F12c — same gate, picked with a recall margin (PASS on familiar phrasing only):** With thresholds picked on world 200 under a 1-pt recall margin and a dog-name cap, the gate passed leaks, retention and the pre-stream KL budget on fresh worlds 5–9 (name leak **16.3%** vs floor 30.0%, closed **1.1%**, T1 held −0.23). On a world whose questions used **new phrasing**, leaks stayed near zero but **retention fell 23–28 pts**. KL after the prose stream stayed at 0.039–0.084 against a 0.003 bar.
- **F12d — prototypes refit over three phrasings (FAIL at checkpoint):** Fitting the dispatcher across three tuning phrasings left routing at **0.920** on one tuning world (bar 0.95); no gate was run.
- **F12e — all 17 prototypes refit, scored on blind held-out phrasings (FAIL):** On four template sets written blind (8 worlds), routing fell to **0.820–0.940** on five worlds and T1 hard dropped **6.4** pts (dog names **−14.6**). The leak levels passed only because joint tuning pushed the gate nearly open: closed leak **31.1%** against F12c's 1.1%.
- **F12f — dispatch space mean-centred (FAIL at checkpoint):** Removing the shared direction of the dispatch codes (its norm is 0.43 of the unit codes) made routing worse on the tuning worlds, **0.920 / 0.939** against 0.968 / 0.997 without it: that direction carried dog-name signal. Under a stop rule committed before it ran, this closed the line.

What the line shows:

- **No read-time gate held both leaks and recall once the question wording changed.** Picked on one phrasing, the gate rejects real facts asked in new words; picked across phrasings, it is pushed nearly open and leaks.
- **Routing fails on a handful of phrasings.** On the tuning worlds, every misrouted dog-name slot under five different dispatchers came from a single statement template per world; on one world, three dispatchers miss the identical 141 slots. Held-out misses were not broken down by template.
- **The memory still disturbs unrelated text after the prose stream.** T4 KL after T3 was never within the 0.003 budget in any study (gate arms 0.039–0.35); no read-time gate touches it.

**Practical consequence:** leaks on a stored person's unstored relations remain unsolved. Use the memory only for single-token answers to stored relations, and expect any gate's protection to hold only for question wordings like those it was tuned on.

## Honest limits

* **Synthetic and small.** 240 invented people × 3 relations per world, one sentence per fact,
  templated questions. Eight closed answers for city and job, invented names for pets. Nothing
  here shows the memory works on natural text, open-domain facts or real user streams.
* **Multi-token answers do not decode (known limitation).** The main tables use first-token
  scoring: a fact counts as recalled when the first answer token is right (`free`), or when every
  name token is top-1 under teacher forcing (`cons.`). Scored on generated text, the memory gets
  the first token of an invented dog's name right 76–85% of the time but the whole name only
  16–18%, because the read adds the answer direction at every decoded position. Reading only at
  the first position drops whole-name recall to 0% (see the
  [F8–F10 addendum](#follow-up-addendum-f8f10-multi-token-answers-and-relation-gating)).
* **It behaves like retrieval, not like learning.** The memory adds a stored answer direction to
  the last residual when a stored subject and relation match. It does not compose facts, reason
  over them, or change what the model knows beyond that lookup.
* **Plain retrieval matches or beats it on static recall at 1.5B.** On Qwen2.5-1.5B, gated BM25
  top-3 reaches 74.6% free / 87.2% constrained against 73.5% / 66.9% (float) and 73.9% / 71.4%
  (ternary), and exact-name lookup reaches 83.3% / 97.0%. The memory keeps two advantages there:
  no added prompt tokens instead of ~36, and nothing to index or retrieve at query time. Its writes,
  however, are told where the answer sits in each statement, which the retrieval arms never get.
* **Corrections hold up only partly.** The memory beats retrieval that keeps every version of a
  fact (68.9% vs 37.6% new-answer recall for BM25 on Qwen) and a plain "most recent wins"
  instruction (by 23–41 points). Against newest-first retrieval the edge survives on Gemma 3 270M
  but not on Qwen2.5-1.5B. Embedding retrieval that keeps only the latest statement per person
  and relation beats it by 6–7 points on generated text.
* **Free vs constrained scoring.** The free-recall wins depend on the scoring rule; see the
  baselines section. Both columns are in every table.
* **Neutrality and locality fail when the gate opens.** The gate keys on the subject alone
  ([`results/f7/`](results/f7)).
  * *Unstored relations:* asked about a stored person's unstored relation, the gate opens on
    97–99% of queries. Gemma 3 270M then answers with one of that person's stored values 93% of
    the time (Qwen2.5-1.5B 32% for closed relations, 75% for name relations). Seven
    pre-registered gates tried to close this; none held once the question wording changed
    ([F11–F12f addendum](#follow-up-addendum-f11f12f-read-time-gates-across-phrasings)).
  * *Prose that mentions a stored person:* 12–16% of the next eight-token continuations contain a
    stored answer, against ≤ 0.2% for an invented name.
  * *After the T3 stream:* the T4 table's near-zero KL was measured before the 16k-token prose
    stream. After it, unrelated prose shows KL 0.11–0.57 (0.57 / 0.14 Float / Ternary on Gemma 3
    270M, 0.37 / 0.11 on Qwen2.5-1.5B), and on Qwen the gate opens on up to 18% of prose tokens.
* **Writes are supervised.** `remember(prefix, target)` is told the answer token and where it goes.
  Only prose goes through the unsupervised surprise-gated path. The noise guard is a mode the
  caller switches on, with its own tuned parameters.
* **The noise guard counts repeats.** One true restatement lands 1–10% of updates and three land
  54–75%. Three repeats of a distractor corrupt 57–81% of facts. Writing the distractor as a
  statement changes nothing.
* **Spiking adds nothing measurable.** Scalar-PESP matches Spike-PESP on all three models. A
  guarded delta rule matches it on both Gemma models and trails by 10.7 points on Qwen2.5-1.5B.
* **Scale.** Recall falls from 86.7% (270M base) to 73.5% (1.5B instruct) and 69.5% (1B
  instruct) with the same recipe; the ternary key code fails outright on Gemma 3 1B-IT. We have
  not separated model size from instruction tuning.
* **No part of the mechanism is new.** One slot per fact behind a similarity gate is GRACE's
  codebook; the read is a modern-Hopfield / dense-associative-memory read (as in HoReN);
  output-side injection follows kNN-LM; the concurrent Prometheus Mind already writes facts from
  text into a memory on a frozen model and uses the answer's unembedding row as the stored value;
  and read-time gates appear in GRACE, MEMOIR, NeuralDB and Told Once. Told Once reports unchanged
  replies to questions about names it was not told. Ordo-M reports no stale answers and no damage
  to other stored facts after overwriting 50 of 500, but finds, as we do, that its memory damages
  prose that mentions a stored entity, and that it stays below retrieval on a real documentation
  domain. The [technical report](docs/technical-report.md#5-related-work) lists prior and
  concurrent work. We have not compared against any of these editors on a standard editing
  benchmark.
* **Overwrites leave stale answers.** 8–17% of overwritten facts still return the old answer
  (9–10% on generated text in the larger worlds, against 0.1–0.5% for retrieval with dedup).
* **Capacity.** The package caps the memory at 8,192 slots by default (`max_slots`). A 5,001-fact
  world needed 8,510 slots, so the generated-text study raised the cap to 16,384.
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
onlineslotdam baselines --model gemma3-270m --out runs   # earlier baseline harness (see the baselines section)
onlineslotdam table runs                                 # same tables as above, from your own run
```

The two pre-registered baseline comparisons run after `onlineslotdam all` for the same model,
one command each:

```bash
onlineslotdam f4c --model gemma3-270m   # first-token comparison: tune on seed 200, eval seeds 0..4 -> runs/f4c
onlineslotdam f4d --model qwen25-1.5b   # generated-text comparison: build 100/1k/5k worlds, tune, eval -> runs/f4d
```

Both read the memory settings from `runs/tuning_<model>.json` (`--memory-tuning` to change it)
and end with the pre-registered verdict (`summary_f4c.json`, `summary_f4d.md`). `--stage` runs
one stage at a time (`tune`, `eval`, `summary`; `build` for f4d) and `--smoke` runs a small
subset as a quick check. On an Apple M-series laptop (MPS), f4c took 15–25 minutes per seed and
f4d about 2.5 hours in all (4–5, 10–11 and 11–12 minutes per seed at 100, 1k and 5k facts). A
re-run of both commands from this package reproduces the published tables; see
[`results/reproduction/`](results/reproduction).

Or stage by stage: `cache`, `train-keys` (or `import-keys`), `tune`, `eval` (see `onlineslotdam --help`). Use
`--model qwen25-1.5b` or `--model gemma3-1b` for the other backbones. On an Apple M-series
laptop (MPS), the published 5-seed evaluations took 6–8 minutes after caching, KeyNet training
2.5–3.5 minutes per seed at 1–1.5B, and the baselines 36 minutes (270M) to 2.4 hours (1.5B).

**Quick check (one seed).** `bash scripts/smoke_gemma270m.sh` builds only the tuning world and
evaluation seed 0, gets one KeyNet, tunes on seed 200 and evaluates seed 0 (under an hour on a
laptop CPU, most of it building caches). Our own re-run of it, on CPU, against the published seed-0 values
([`results/smoke/`](results/smoke)):

| Gemma 3 270M, seed 0, held-out recall (free, first token) | Float-Delta | Ternary-Spike | T4 KL |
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
| Outside baselines, first token (tables above) | `onlineslotdam f4c` | `results/f4c2/` |
| Embedding retrieval with latest-value dedup, generated text | `onlineslotdam f4d` | `results/f4d/` |
| Outside baselines (earlier harness) | `onlineslotdam baselines` | `results/<model>/baselines_<model>.json` |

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
  baselines.py  earlier outside-baselines harness (in-context, BM25, exact-name RAG)
  f4c.py        pre-registered outside baselines, damage-matched gates, first-token scoring
  f4d.py        sentence-encoder retrieval with latest-value dedup, generated-text scoring (Qwen)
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
