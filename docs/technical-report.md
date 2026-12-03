# OnlineSlotDAM: write-once fact memory for frozen small language models

*Technical report, December 2026. Code, result files and checkpoints: see the [README](../README.md).*

## Abstract

We describe OnlineSlotDAM, an external associative memory that lets a frozen causal language
model acquire facts from a text stream without gradient updates. Each fact occupies one slot
addressed by a learned subject key and an untrained relation key read from the model's own
residual stream; the slot's value is the unembedding direction of the answer token (as in the
concurrent Prometheus Mind), added to the final residual at read time. Three small mechanisms make the memory usable as a stream
consumer: online centring of relation keys, a background-habituation filter that refuses slots
for generic prose, and a familiarity gate on reads. A spiking variant stores 70%-silent ternary
keys and values and updates slots through per-coordinate leaky integrate-and-fire (LIF) error
neurons. On a synthetic world of 720 facts per seed, the memory recalls 86.7% of facts from
held-out paraphrases on Gemma 3 270M (82.2% ternary), 73.5% on Qwen2.5-1.5B-Instruct (73.9%
ternary) and 69.5% on Gemma 3 1B-IT (57.3% ternary), keeps ≥ 97.9% of that after 16k tokens of
unrelated stream, and changes next-token predictions on unrelated prose by a mean KL of at most
0.001 (a prose set on which its gate almost never opens; see Limitations). Writes are supervised:
each statement is written together with its answer token and position. In a pre-registered
comparison with outside baselines on the same worlds, how recall is scored decides the ranking.
Scored on the free first token, the memory beats every prompt-based method on Gemma 3 270M,
including an exact-name retrieval oracle (+27.7 points over gated BM25). Scored among the answer
candidates (constrained), its lead over gated BM25 shrinks to +7.9 and the oracle beats it. On
Qwen2.5-1.5B, gated BM25 ties it on free recall and beats it by 16–20 points on constrained
recall. The memory's consistent advantage is corrections: after one overwrite the float memory
gives the new answer 19 (Qwen2.5) and 28 (Gemma 3 270M) points more often than the best retrieval
arm, the exact-name oracle, though against retrieval with no recency rule.

## 1. Problem

A small model deployed locally is frozen. We want it to take in a stream of statements
("By profession, Liam Kor is a pilot.") and afterwards answer questions phrased differently
("Ask Liam Kor about work: Liam Kor is a"), to accept corrections, to ignore text that states no
fact, and to behave exactly as before on everything unrelated. We restrict ourselves to what can
run beside the forward pass on a laptop: no backpropagation through the model, no growing
prompt, one extra matrix product per token.

## 2. Method

**Sites.** Let `h_k(t)` be the residual stream after block `k` at token `t`, and `h_L(t)` the
residual after the last block, just before the final norm. The memory reads `h_k` at about 65%
depth (block 12 of 18, 17 of 26, 18 of 28) and `h_L`, and writes only into `h_L`. Since nothing
the memory adds feeds back into any block, all experiments run on activations cached once.

**Subject key.** `KeyNet` maps whitened `h_k` to a 320-dimensional unit vector with one causal
attention pool: `s0(t) = norm(P · Σ_{u≤t} softmax_u(8 · ⟨W_q x̂_t, W_k x̂_u⟩) x̂_u)`, with
`x̂ = norm(Whiten(h_k))`, `W_q, W_k ∈ ℝ^{64×d}`, `P ∈ ℝ^{320×d}`. It is trained once per backbone
on a separate world of 600 people × 9 relations (colour, fruit, instrument, sport, sister,
password, animal, language, nickname), never on the evaluation relations, with a multi-positive
InfoNCE loss over the final token (positives: the same person in another statement, question or
relation) and a hinge that pushes generic TinyStories positions below cosine 0.3 to every stored
subject. 1,500 Adam steps, 384 facts per step. (The Gemma 3 270M results use an earlier KeyNet
trained over 800 people with an additional relation-key and joint-key contrastive loss; retraining
with the subject-only recipe above gives about 4–5 points lower recall on that model. The README's
reproduction section has the comparison.) The addressing key is centred:
`s = norm(s0 − μ_s)` with `μ_s` the mean statement key on the tuning world.

**Relation key.** `r0 = norm(h_L)`, untrained. Before matching, both the query and every stored
relation key are centred by a Bayesian running mean of what has been stored,
`μ̂_r = (n0 μ_r,init + Σ_j r0_j) / (n0 + m)`, `n0 = 8`. A fixed mean estimated on other relations
leaves a shared direction that makes two relations of one person look alike; online centring
tracks the relations actually present.

**Read.** For slots `j = 1..m` with keys `(Ks_j, Kr_j, Ks0_j)` and values `V_j`:
`a_j = relu(⟨s, Ks_j⟩)^3 · relu(⟨r, Kr_j⟩)`, `w = softmax(200 · a)` over slots with `a_j > 0`,
`y = Σ_j w_j V_j`. The output `α y` is added to `h_L` only if the familiarity
`max_j relu(⟨s0, Ks0_j⟩) ≥ θ_s0`. The gain is `α = b · median‖h_L‖` measured on prose.

**Write.** Writes are supervised: the caller supplies each statement together with its answer
token and the position it follows (`remember(prefix, target)`). The only unsupervised write path
is the surprise-gated rule used on the prose stream in T3. Given a statement position with answer
token `x`, target `v = U_x / ‖U_x‖` (the unit
unembedding row) and error `e = v − y`. If some slot outside an 8-token refractory window has
`⟨s, Ks_j⟩ ≥ τ_s` and `⟨r, Kr_j⟩ ≥ τ_r`, the best such slot is updated; otherwise a new slot is
allocated with value `v`, unless its subject key matches more than 0.2% of a bank of 2,048
subject keys computed on unrelated prose at cosine ≥ θ_bg (background habituation).

**Update rules.** *Delta*: `V_j ← clip(V_j + e, 2)`. *Spike-PESP*: each slot carries `d_model`
error integrators; `u = β_e R_j + e`, spikes `z = sign(u) · 1[|u| > θ_sp] ∈ {−1, 0, +1}^d`,
`R_j ← clip(u − θ_sp z, 3)`, `V_j ← clip(V_j + η_sp z, 2)`. In guard mode, statements whose
relation match is weak but whose subject matches are routed into an existing slot's integrator,
and a higher `θ_sp` means a single distractor seldom moves enough coordinates to change the
answer, while three consistent restatements do. Guard mode is switched on by the caller and uses
its own calibrated parameters, separate from the one-shot settings. *Scalar-PESP* is a
non-spiking control: the same leaky integrator over the whole error vector, applied in one step
when its norm crosses a threshold, instead of per-coordinate spikes.

**Ternary codes.** `tern_k(x)` keeps the `k` largest-magnitude coordinates as
`sign(x_i)/√k` and zeroes the rest. Ternary-Spike applies it to subject keys (`k = 96` of 320),
relation keys and initial values (`k ≈ 0.3 d_model`): 70% silent, 2 bits per coordinate.

**Calibration.** All thresholds are chosen on a tuning world (seed 200) built from three relations
that appear nowhere else (vehicle, drink, teacher), in this order: read gain and gate subject to
mean KL ≤ 0.0005, loss rise ≤ 0.5% and ≤ 1% top-1 changes on 20k prose tokens, maximising
held-out recall; then `(τ_s, τ_r)` maximising `new − 0.5·old + 0.5·untouched` on overwrites;
then one-shot and guard-mode LIF parameters. Evaluation worlds (seeds 0–4) are generated after
calibration and never inform it.

## 3. Evaluation world and suites

Per seed: 240 invented people (two-syllable pseudo-names), each with a home city and a job (8
single-token choices each) and a dog with an invented name; ten templates per relation, of which
seven are statement templates and three are held out for queries; every statement preceded by a
TinyStories sentence. T1 writes the 720 statements once and queries each fact on its three
held-out templates (2,160 queries). T2 restates 120 city/job facts with a new answer and a new
template. T2-noise presents 60 of those updates three times and gives the other 60 a single fake
distractor. T3 streams 16k unrelated tokens, writing any token whose loss with the memory
attached exceeds a surprise threshold, then repeats T1. T4 measures KL to the unedited model
over 20k unrelated tokens. Scoring is the first answer token, either over the whole vocabulary
(free) or among the candidates (constrained).

## 4. Results

Means over seeds 0–4; see the README for the full tables and `results/` for per-seed values.

| | Gemma 3 270M | Qwen2.5-1.5B-IT | Gemma 3 1B-IT |
| --- | ---: | ---: | ---: |
| Float-Delta held-out recall, free / constrained | 86.7 / 85.5 | 73.5 / 66.9 | 69.5 / 63.6 |
| Scalar-PESP (non-spiking control) held-out recall | 82.1 | not run | not run |
| Spike-PESP held-out recall | 82.2 | 69.5 | 67.3 |
| Ternary-Spike held-out recall, free / constrained | 82.2 / 81.1 | 73.9 / 71.4 | 57.3 / 57.2 |
| Scalar-PESP T2-noise new / keep | 74.3 / 73.2 | not run | not run |
| Spike-PESP T2-noise new / keep | 73.4 / 73.9 | 65.0 / 57.7 | 58.4 / 52.3 |
| Ternary-Spike T2-noise new / keep | 74.0 / 71.1 | 75.3 / 68.0 | 54.7 / 43.1 |
| Float-Delta T2-noise keep (no guard) | 3.7 | 5.7 | 6.6 |
| T3 retention (Float / Ternary) | 99.8 / 99.5 | 98.4 / 97.9 | 98.6 / 99.1 |
| T4 mean KL (Float / Ternary) | 0.0010 / 0.0002 | 0.0000 / 0.0000 | 0.0003 / 0.0003 |
| Subject-key paraphrase cosine (float) | 0.88 | 0.82 | 0.76 |
| Relation cross-cosine, float → ternary | −0.028 → −0.019 | +0.145 → −0.011 | −0.013 → −0.025 |

**What each mechanism buys (Gemma 3 270M).**
The first two ablations come from an earlier run on the same model and seeds
(`results/gemma3-270m/eval_gemma3-270m_float_v2.json`), not the packaged pipeline.
* *Online relation centring:* +4.3 points held-out recall and +4.6 points identity recall over a
  fixed tuning-world mean (86.5 vs 82.2 held-out); the relation cross-cosine moves from +0.095 to
  −0.028.
* *Background habituation:* in the earlier run, recall unchanged and T4 mean KL 1.41 → 0.0011
  (without the filter the gate opened on 9.2% of prose tokens). In the packaged pipeline T4 is
  measured before the T3 prose stream, the gate opens on none of the T4 prose tokens with or
  without the filter, and the ablation shows no difference (Qwen2.5 and Gemma 3 1B tables). On the
  16k-token stream the filter refuses about 470–720 prose writes per seed, but about 1,500–2,350
  prose writes are still accepted, and we do not measure T4 after them.
* *Guarded updates:* with a delta rule a single fake statement overwrites the fact (3.7% kept);
  with per-coordinate spikes in guard mode 73.9% are kept while 73.4% of true three-shot
  updates still land, at 96.2% coordinate silence. The non-spiking Scalar-PESP control does as
  well (73.2% kept, 74.3% of updates land), so the robustness comes from leaky integration of
  the error, not from spiking. The comparison is also partly guard vs no guard: the delta rule has
  no guarded path, true updates repeat the identical statement three times while a distractor
  appears once (so the guard can act as a repeat count), and the distractor is written in a
  held-out query template rather than a statement template.
* *Key codes:* ternary keys (16× smaller) cost 4.5 points on Gemma 3 270M; strictly binary
  FlyHash winner-take-all codes (64 of 1,024 active) cost 25.9 points.

**Across backbones.** The float memory transfers with no change to the recipe, losing recall as
the subject keys get worse at aligning paraphrases. The ternary code behaves differently per
model. On Qwen2.5 the float relation keys share a strong positive component across a person's
relations; keeping only the largest coordinates removes it, and Ternary-Spike matches the float
memory (73.9 vs 73.5; per-seed differences −2.6 to +2.4, so not a real gain). On Gemma 3 1B-IT
that component is already absent and the subject keys align paraphrases less well, so
ternarisation only removes signal (−12.2 points). Continuous keys with spike updates trail the
float memory by 4.5 points on Gemma 3 270M, 4.0 on Qwen2.5 and 2.2 on Gemma 3 1B; the ternary key
code's cost is model-dependent.

**Outside baselines.** A pre-registered comparison on identical worlds and queries, with one
scorer for every arm, sentence-level retrieval, and gates tuned on seed 200 to the same damage
budget (`results/f4c2/`). The base model alone recalls 0.1%. Putting all 720 statements in the
prompt (~18k tokens) gives 7.9% on Gemma 3 270M, whose local attention cannot reach most of the
prompt, and 21.7% on Qwen2.5-1.5B. Gated BM25 top-3 gives 58.9% and 74.6%. An oracle that
retrieves every sentence containing the queried person's exact name gives 66.6% and 83.3% (97.0%
constrained). Pre-registered verdicts, on free first-token recall: on Gemma 3 270M the memory wins
(+27.7 points over gated BM25, 5/5 seeds, p = 0.0003); on Qwen2.5-1.5B the result is
inconclusive, because BM25 ties the memory (74.6 vs 73.5; per-seed memory minus BM25 −13.0,
+1.2, −7.8, +15.7, −1.2).

**Free vs constrained scoring.** Free scoring asks for the right answer's first token on top of
the whole vocabulary; constrained scoring asks only that it outrank the other candidates. The
memory adds the answer's unembedding row to the last residual at exactly the scored position,
which free scoring rewards; retrieved text has to be read and acted on by the model, which
constrained scoring isolates better. Under constrained scoring the ranking changes:

| Constrained held-out recall | Gemma 3 270M | Qwen2.5-1.5B |
| --- | ---: | ---: |
| Memory, float / ternary | 85.5 / 81.1 | 66.9 / 71.4 |
| BM25 top-3, gated | 77.6 | 87.2 |
| BM25 top-3 | 79.3 | 90.0 |
| Exact-name oracle | 86.7 | 97.0 |

On Gemma 3 270M the memory's lead over gated BM25 drops to +7.9 and the oracle beats it; on
Qwen2.5-1.5B retrieval wins by 16–20 points. Both metrics are reported for every arm in the README.

**Corrections.** After one correction, retrieval shows the old and new statements together. New
answer recall: float memory 78.6 vs gated BM25 41.3 and exact-name oracle 50.4 on Gemma 3 270M
(+37.3, +28.2); 68.9 vs 37.6 and 49.9 on Qwen2.5-1.5B (+31.3, +19.0; Ternary-Spike 62.2, +12.3
over the oracle). This is the memory's consistent advantage, but the retrieval arms keep every
version of a fact with no newest-first or per-name dedupe rule, which is the fairer comparison
and is not yet run. Dense retrieval from the frozen model's own hidden states fails (25%); a
sentence-encoder retrieval baseline is being run separately. One caveat favours the memory: its
writes are told where the answer sits in each statement, which the retrieval arms never are.

**Cost.** A query costs one forward pass over the question plus one read over 720 slots (about
0.2 ms), with no added prompt tokens; retrieval adds about 36 tokens per question for top-3. At
batch size 1 on an M-series GPU, Qwen2.5-1.5B answered in a median 43–44 ms with the memory
against 64–68 ms with BM25 or exact-name retrieval, and 43 ms for the base model alone. On Gemma
3 270M gated BM25 was faster (49 ms vs 55 ms for the memory and the base model). Other jobs
shared the machine, so these vary about 3× between seeds. The sparse codes shrink key
storage 10–16×, but NumPy sparse scoring on a laptop CPU is far slower than dense float32 BLAS
(66–225 ms vs 0.4 ms for 1,000 queries × 1,200 slots), so their benefit today is memory, not
speed.

## 5. Related work

Each part of the mechanism has a clear ancestor. GRACE (Hartvigsen et al., 2022, arXiv
2211.11031) keeps a codebook of keys at one layer with a deferral radius and adds or updates one
entry per edit, which is the closest prior design. SERAC (Mitchell et al., 2022, arXiv 2206.06520)
pairs an edit memory with a scope classifier, the role our familiarity gate plays. Larimar (Das
et al., 2024, arXiv 2403.11901) adds an external episodic memory for one-shot editing and
forgetting; T-Patcher (Huang et al., 2023, arXiv 2301.09785) and WISE (Wang et al., 2024, arXiv
2405.14768) add neurons or side memories with routing for continual edits. Weight-editing methods
such as ROME (Meng et al., 2022, arXiv 2202.05262) and MEMIT (arXiv 2210.07229) instead change
model weights. Injecting a retrieved answer at the output follows kNN-LM (Khandelwal et al.,
2020, arXiv 1911.00172). The read, a sharpened similarity followed by a high-temperature softmax
over stored patterns, is a dense associative memory / modern Hopfield read (Krotov & Hopfield,
2016, arXiv 1606.01164; Ramsauer et al., 2020, arXiv 2008.02217). The per-coordinate spike
updates are Sigma-Delta error coding (O'Connor & Welling, 2016, arXiv 1611.02024), and the binary
baseline is FlyHash (Dasgupta, Stevens & Navlakha, Science 2017). The prompt-based baselines
belong to the in-context and retrieval editing family of IKE (Zheng et al., 2023, arXiv
2305.12740) and MeLLo / MQuAKE (Zhong et al., 2023, arXiv 2305.14795).

**Recent editors with a gated key-value memory.** NeuralDB (Fei et al., 2025, arXiv 2507.18028)
represents edited facts as a neural key-value database with a non-linear gated retrieval module
that acts only when a query involves an edited fact, and edits 10,000 facts on ZsRE and
CounterFact. MEMOIR (Wang et al., 2025, arXiv 2506.07899) writes edits into a residual memory
module, confining each edit to its own sparse subset of parameters and matching activation
patterns at inference to decide which edits apply. HoReN (Fang et al., 2026, arXiv 2605.08143)
wraps one MLP layer with a codebook whose entries are also Hopfield patterns, retrieved by angular
similarity and refined by damped Hopfield dynamics so paraphrases reach the right entry; its read
is close to ours. EngramEdit (Cai et al., 2026, arXiv 2610.10533) updates the shared n-gram
embeddings of a conditional-memory model so that an edited fact comes out across wordings.

**Concurrent work on memory for frozen models.** Three recent preprints attach a memory to a
frozen model without changing its weights. Prometheus Mind (Wind, 2026, arXiv 2601.15324) stores
facts in a table read through an attention key and value near the top of Qwen3-4B, and its stored
value is the answer token's unembedding row, the same value we use; facts are extracted by
trained adapters, and it has no write gate, correction mechanism or baseline comparison. Told Once
(Washburn, 2026, Zenodo, doi:10.5281/zenodo.24231887) adds one entry per name to the built-in
n-gram lookup memory of DeepSeek-V4.1-Flash, solving each entry's value offline, and reports
replies on untold questions identical to the unedited model's. Ordo-M (Gavrilov, writing as
Gavery, 2026, alphaXiv: https://www.alphaxiv.org/abs/2608.ordo-m-sparse-memory-frozen-model)
grafts trainable per-entity value slots, addressed by entity name, onto a frozen Qwen3-8B with a
positional gate, and reports overwriting 50 of 500 facts with no change to the other 450; its
slots are trained by gradient and its implementation is not released. All three report stronger
locality than our T4 test shows, and Ordo-M's overwrites leave no stale answers where ours leave
8–17%.

**What this report adds.** Not the mechanism: one slot per fact (GRACE), the Hopfield-style read
(HoReN) and the unembedding-row value (Prometheus Mind) all exist. The contribution is the
combination (one-pass writes from a stream with a background-habituation filter on new slots, a
familiarity gate on reads, overwrite on correction, a trained subject key with a separately
centred untrained relation key) and a pre-registered comparison against in-context and retrieval
baselines matched for damage on the same world. We have not compared against GRACE, WISE,
Larimar, NeuralDB, MEMOIR, HoReN or the three concurrent works on a standard editing benchmark,
and our synthetic world cannot be scored on theirs.

## 6. Limitations

* **Synthetic world.** 240 people and three relations per seed, 720 templated facts, mostly closed
  answer sets (eight single-token choices for city and job), one sentence per fact. The memory is
  a learned lookup keyed on the model's own states; it does not compose or reason over stored
  facts.
* **Scoring decides the comparison.** First-token free scoring favours the memory; under
  constrained scoring, retrieval wins at 1.5B and the oracle wins at 270M (Section 4).
* **Neutrality is tested where the gate stays shut.** T4's prose opens the gate on 0.0% of tokens
  (0.04–0.08% on Gemma 3 1B), so the low KL shows the gate stays closed on unrelated text, not
  that an open gate is harmless. T4 is measured before the T3 stream adds its prose writes, and
  there is no locality test with a stored subject and an unstored relation, or prose that
  mentions a stored person. Because the read renormalises over every matching slot, an open gate
  injects a full-strength value whenever any slot matches. The 270M evaluation lands at KL 0.0010,
  above the 0.0005 calibration bar.
* **Writes are supervised.** Each fact is written with its answer token and position; only prose
  goes through the unsupervised surprise-gated path, and the noise guard is a caller-enabled mode
  with its own parameters.
* **Spiking adds little on its own.** Scalar-PESP matches Spike-PESP on Gemma 3 270M (and was not
  run on the larger models); ternary codes cost 4.5 points on Gemma 3 270M and 12.2 on Gemma 3 1B.
* **Scale and KeyNet.** Recall drops with scale and instruction tuning in our three backbones, and
  we cannot separate the two. The Gemma 3 270M numbers use an earlier KeyNet recipe; the packaged
  recipe gives 4–5 points less on that model.
* **Overwrites leave stale answers** for 8–17% of facts.
* **Capacity.** We have not tested more than ~1,200 slots; the implementation is capped at 8,192
  slots and raises an error beyond that. Multi-token answers beyond first-token scoring and
  natural-language streams are untested.

## 7. Reproducibility

Every number above is in a JSON file under `results/`, produced by the commands in the README.
World generation is deterministic in the seed and tokenizer; calibration never reads an
evaluation seed; backbone revisions are pinned in `onlineslotdam/models.py`. Re-running the
packaged pipeline reproduces the published per-seed metrics exactly when given the same inputs
(Qwen2.5-1.5B from its original caches and KeyNets; Gemma 3 270M with the released KeyNet).
