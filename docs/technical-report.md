# OnlineSlotDAM: write-once fact memory for frozen small language models

*Technical report, December 2026. Code, result files and checkpoints: see the [README](../README.md).*

## Abstract

We describe OnlineSlotDAM, an external associative memory that lets a frozen causal language
model acquire facts from a text stream without gradient updates. Each fact occupies one slot
addressed by a learned subject key and an untrained relation key read from the model's own
residual stream; the slot's value is the unembedding direction of the answer token, added to the
final residual at read time. Three small mechanisms make the memory usable as a stream
consumer: online centring of relation keys, a background-habituation filter that refuses slots
for generic prose, and a familiarity gate on reads. A spiking variant stores 70%-silent ternary
keys and values and updates slots through per-coordinate leaky integrate-and-fire (LIF) error
neurons. On a synthetic world of 720 facts per seed, the memory recalls 86.7% of facts from
held-out paraphrases on Gemma 3 270M (82.2% ternary), 73.5% on Qwen2.5-1.5B-Instruct (73.9%
ternary) and 69.5% on Gemma 3 1B-IT (57.3% ternary), keeps ≥ 97.9% of that after 16k tokens of
unrelated stream, and changes next-token predictions on unrelated prose by a mean KL of at most
0.001. In a pre-registered comparison with outside baselines, the memory beats every prompt-based
method on Gemma 3 270M, including an exact-name retrieval oracle. On Qwen2.5-1.5B plain BM25
retrieval ties it on static recall and the oracle beats it, but the memory leads every retrieval
method by more than 30 points on corrections.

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

**Write.** Given a statement position with answer token `x`, target `v = U_x / ‖U_x‖` (the unit
unembedding row) and error `e = v − y`. If some slot outside an 8-token refractory window has
`⟨s, Ks_j⟩ ≥ τ_s` and `⟨r, Kr_j⟩ ≥ τ_r`, the best such slot is updated; otherwise a new slot is
allocated with value `v`, unless its subject key matches more than 0.2% of a bank of 2,048
subject keys computed on unrelated prose at cosine ≥ θ_bg (background habituation).

**Update rules.** *Delta*: `V_j ← clip(V_j + e, 2)`. *Spike-PESP*: each slot carries `d_model`
error integrators; `u = β_e R_j + e`, spikes `z = sign(u) · 1[|u| > θ_sp] ∈ {−1, 0, +1}^d`,
`R_j ← clip(u − θ_sp z, 3)`, `V_j ← clip(V_j + η_sp z, 2)`. In guard mode, statements whose
relation match is weak but whose subject matches are routed into an existing slot's integrator,
and a higher `θ_sp` means a single distractor seldom moves enough coordinates to change the
answer, while three consistent restatements do.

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
| Float-Delta held-out recall | 86.7 | 73.5 | 69.5 |
| Spike-PESP held-out recall | 82.2 | 69.5 | 67.3 |
| Ternary-Spike held-out recall | 82.2 | 73.9 | 57.3 |
| Ternary-Spike T2-noise new / keep | 74.0 / 71.1 | 75.3 / 68.0 | 54.7 / 43.1 |
| Float-Delta T2-noise keep | 3.7 | 5.7 | 6.6 |
| T3 retention (Float / Ternary) | 99.8 / 99.5 | 98.4 / 97.9 | 98.6 / 99.1 |
| T4 mean KL (Float / Ternary) | 0.0010 / 0.0002 | 0.0000 / 0.0000 | 0.0003 / 0.0003 |
| Subject-key paraphrase cosine (float) | 0.88 | 0.82 | 0.76 |
| Relation cross-cosine, float → ternary | −0.028 → −0.019 | +0.145 → −0.011 | −0.013 → −0.025 |

**What each mechanism buys (Gemma 3 270M).**
* *Online relation centring:* +4.3 points held-out recall and +4.5 points identity recall over a
  fixed tuning-world mean (86.1 vs 81.8); the relation cross-cosine moves from +0.095 to −0.028.
* *Background habituation:* recall unchanged, T4 mean KL 1.41 → 0.0011; on the 16k-token stream
  it refuses 400–850 prose writes.
* *LIF error spikes:* with a delta rule a single fake statement overwrites the fact (3.7% kept);
  with per-coordinate spikes in guard mode 73.9% are kept while 73.4% of true three-shot
  updates still land, at 96.2% coordinate silence.
* *Key codes:* ternary keys (16× smaller) cost 4.5 points on Gemma 3 270M; strictly binary
  FlyHash winner-take-all codes (64 of 1,024 active) cost 25.9 points.

**Across backbones.** The float memory transfers with no change to the recipe, losing recall as
the subject keys get worse at aligning paraphrases. The ternary code behaves differently per
model. On Qwen2.5 the float relation keys share a strong positive component across a person's
relations; keeping only the largest coordinates removes it, and Ternary-Spike edges past the
float memory. On Gemma 3 1B-IT that component is already absent and the subject keys align
paraphrases less well, so ternarisation only removes signal (−12.2 points). Continuous keys with
spike updates track the float memory within 2.2 points on every backbone; we read this as the
update rule being robust and the 2-bit key code being model-dependent.

**Outside baselines.** A pre-registered comparison on identical worlds and queries, with one
scorer for every arm, sentence-level retrieval, and gates tuned on seed 200 to the same damage
budget (`results/f4c2/`). The base model alone recalls 0.1%. Putting all 720 statements in the
prompt (~18k tokens) gives 7.9% on Gemma 3 270M, whose local attention cannot reach most of the
prompt, and 21.7% on Qwen2.5-1.5B. Gated BM25 top-3 gives 58.9% and 74.6%. An oracle that
retrieves every sentence containing the queried person's exact name gives 66.6% and 83.3% (97.0%
constrained). Pre-registered verdicts: on Gemma 3 270M the memory wins (+27.7 points over gated
BM25, 5/5 seeds, p = 0.0003); on Qwen2.5-1.5B the result is inconclusive, because BM25 ties the
memory on recall (74.6 vs 73.5) while the memory leads every retrieval arm by more than 30 points
on corrections: after one correction, retrieval shows the old and new statement together and the
model gives the new answer 37.6% of the time (BM25) against 68.9% for the float memory. Dense
retrieval from the frozen model's own hidden states fails (25%); a sentence-encoder retrieval
baseline is being run separately. One caveat favours the memory: its writes are told where the
answer sits in each statement, which the retrieval arms never are.

**Cost.** A query costs one forward pass over the question plus one read over 720 slots (about
0.2 ms), with no added prompt tokens; retrieval adds about 36 tokens per question for top-3. At
batch size 1 on an M-series GPU, Qwen2.5-1.5B answered in a median 43–44 ms with the memory
against 64–68 ms with BM25 or exact-name retrieval (other jobs shared the machine, so these vary
about 3× between seeds). The sparse codes shrink key
storage 10–16×, but NumPy sparse scoring on a laptop CPU is far slower than dense float32 BLAS
(66–225 ms vs 0.4 ms for 1,000 queries × 1,200 slots), so their benefit today is memory, not
speed.

## 5. Limitations

The world is synthetic: 720 templated facts per seed, mostly closed answer sets, one sentence per
fact. Scoring is first-token. The memory is a learned lookup keyed on the model's own states; it
does not compose or reason over stored facts. At 1.5B, plain BM25 retrieval ties it on static recall
and an exact-name oracle outperforms it; its advantage there is corrections. Recall drops with scale and instruction tuning in our three backbones, and we
cannot separate the two. 8–17% of overwritten facts still return the stale answer. We have not
tested multi-token answers beyond first-token scoring, natural-language streams, or more than
~1,200 slots.

## 6. Reproducibility

Every number above is in a JSON file under `results/`, produced by the commands in the README.
World generation is deterministic in the seed and tokenizer; calibration never reads an
evaluation seed; backbone revisions are pinned in `onlineslotdam/models.py`. Re-running the
packaged pipeline reproduces the published per-seed metrics exactly when given the same inputs
(Qwen2.5-1.5B from its original caches and KeyNets; Gemma 3 270M with the released KeyNet).
