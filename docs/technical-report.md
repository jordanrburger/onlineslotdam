# OnlineSlotDAM: write-once fact memory for frozen small language models

*Technical report, December 2026. Code, result files and checkpoints: see the [README](../README.md).*

## Abstract

We describe OnlineSlotDAM, an external associative memory that lets a frozen causal language
model take facts from a text stream without gradient updates, and we report mostly negative
results from comparing it with retrieval. Each fact occupies one slot addressed by a learned
subject key and an untrained relation key read from the model's own residual stream; the slot's
value is the unembedding row of the answer token (as in the concurrent Prometheus Mind), added to
the final residual at read time. A familiarity gate decides whether to read, and a
background-habituation filter refuses slots for generic prose. A spiking variant stores
70%-silent ternary codes. No part of this mechanism is new.

The main result is a loss. In a pre-registered study on Qwen2.5-1.5B-Instruct scored by exact
match of the generated answer, on synthetic worlds of 1,002 and 5,001 facts, embedding retrieval
that keeps only the latest statement per subject and relation gives the corrected answer 6.5
points more often than the memory at 1k facts (74.4% vs 67.9%) and 5.9 points more often at 5k
(68.7% vs 62.8%), ahead in 9 of 10 seeds. On static facts at the same model size, an earlier
pre-registered comparison finds gated BM25 top-3 ahead by 20.3 points when each method ranks the
right answer among the candidates (87.2% vs 66.9%). The memory's one lead on generated text, 12.4
points on hard paraphrases at 1k facts, is the doing of the retrieval arm's damage gate: against
the same retriever without the gate the memory is 13.6 points behind.

The memory holds up in three narrower settings:
* on a tiny model (Gemma 3 270M), which barely uses facts placed in its prompt, it beats every
  prompt-based method on first-token recall (+27.7 points over gated BM25), although its lead
  among the answer candidates (+7.9) is not significant;
* against gated retrieval told that the most recent statement wins, it leads by 23–41 points on
  corrections;
* it adds no tokens to the prompt.

It also has four weak points:
* it gets the first token of multi-token answers right 76–85% of the time but the whole
  generated answer only 16–18%;
* its near-zero effect on unrelated prose (mean KL ≤ 0.001) holds only before prose is streamed
  in; after a 16k-token stream the KL is 0.11–0.57;
* the read gate opens on 97–99% of questions about a stored person's unstored relations, and
  then often injects a stored answer;
* its noise guard works by counting repeats, not by judging content.

Writes are supervised: each statement is written with its answer token and position. Unless
marked otherwise, recall figures in Section 4 are first-token scores.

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
(free) or among the candidates (constrained; for multi-token names, every token top-1 under
teacher forcing). No number in Section 4 before "Generated text and latest-value dedup" scores
generated text.

## 4. Results

Means over seeds 0–4; see the README for the full tables and `results/` for per-seed values.

| | Gemma 3 270M | Qwen2.5-1.5B-IT | Gemma 3 1B-IT |
| --- | ---: | ---: | ---: |
| Float-Delta held-out recall, free / constrained | 86.7 / 85.5 | 73.5 / 66.9 | 69.5 / 63.6 |
| Scalar-PESP (non-spiking control) held-out recall | 82.1 | not run | not run |
| Spike-PESP held-out recall | 82.2 | 69.5 | 67.3 |
| Ternary-Spike held-out recall, free / constrained | 82.2 / 81.1 | 73.9 / 71.4 | 57.3 / 57.2 |
| Scalar-PESP T2-noise new / keep | 74.3 / 73.2 | 69 / 58 (follow-up) | 54 / 52 (follow-up) |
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
  prose writes are still accepted. Measured after the stream, T4 KL rises to 0.57 (Float) and 0.14
  (Ternary) on Gemma 3 270M and to 0.37 and 0.11 on Qwen2.5-1.5B. Without the filter it reaches
  16.4 and 0.76. The filter limits the damage but does not prevent it.
* *Guarded updates:* with a delta rule a single fake statement overwrites the fact (3.7% kept);
  with per-coordinate spikes in guard mode 73.9% are kept while 73.4% of true three-shot
  updates still land, at 96.2% coordinate silence. The non-spiking Scalar-PESP control does as
  well (73.2% kept, 74.3% of updates land). A delta rule given the same guarded path does as well
  as Spike-PESP on both Gemma models. It trails by 10.7 points on Qwen2.5-1.5B. Scalar-PESP and
  Spike-PESP do not differ on any model. The guard works by counting repeats: one true restatement
  lands 1–10% of updates and three land 54–75%. Three repeats of a distractor corrupt 57–81% of
  facts. Writing the distractor as a statement changes nothing.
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
budget (`results/f4c2/`). On Qwen2.5-1.5B the memory loses: scored among the answer candidates,
gated BM25 top-3 recalls 87.2% of held-out facts against 66.9% for the float memory (Holm
p = 0.016) and 71.4% for the ternary one (p = 0.024). The rest of this paragraph uses free
first-token scoring, on which the pre-registered verdicts were defined. The base model alone recalls 0.1%. Putting all 720 statements in the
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

On Gemma 3 270M the memory's lead over gated BM25 drops to +7.9, which is not significant (Holm
p = 0.48), and the oracle beats it. On Qwen2.5-1.5B retrieval wins by 16–20 points (Holm p = 0.016
float, 0.024 ternary). Both metrics are reported for every arm in the README.

**Corrections.** After one correction, retrieval shows the old and new statements together. New
answer recall: float memory 78.6 vs gated BM25 41.3 and exact-name oracle 50.4 on Gemma 3 270M
(+37.3, +28.2); 68.9 vs 37.6 and 49.9 on Qwen2.5-1.5B (+31.3, +19.0; Ternary-Spike 62.2, +12.3
over the oracle). These retrieval arms keep every version of a fact with no newest-first or
dedup rule.

A follow-up (`results/f7/`) adds newest-first rules on the same worlds, scored on first token
and on generated text. With a newest-first rule the edge shrinks:
* *Rules without labels:* on Gemma 3 270M the memory still beats all four of them by 16–43 points
  (Holm p < 0.05 under both scorings). Two of them keep only the newest statement that names the
  person; two order everything oldest to newest under a "prefer the latest" instruction.
* *Qwen2.5-1.5B:* the memory ties exact-name newest-statement retrieval (−4.0, p = 0.81).
* *Per-(person, relation) supersede oracle:* against the exact-name version, the memory is +6.7 on
  Gemma 3 270M and −7.3 on Qwen2.5-1.5B (neither significant).
* *Keeping only the newest statement per name:* this discards most other facts about the person;
  untouched-fact recall falls to 16.5–24.2%.
* *A "prefer the latest" instruction* does not help either model.

Dense retrieval from the frozen model's own hidden states
fails (25%). One caveat favours the memory: its writes are told where the answer sits in each
statement, which the retrieval arms never are.

**Generated text and latest-value dedup.** A second pre-registered study (`results/f4d/`) asks
whether the correction edge survives the common production default:
* *Worlds:* the same generator at 1,002 and 5,001 facts, with 25% of people corrected.
* *Model and seeds:* Qwen2.5-1.5B-Instruct only; tuned on seed 200 at 1k, scored on seeds 0–4.
* *Questions:* held-out templates, plus hard paraphrases that share no content word with any
  template of the relation.
* *Retrieval:* a bge-base sentence encoder, top sentence prepended.
* *Scoring:* exact match of the generated text for every arm.

The primary comparison arm keeps only the newest statement per (subject, relation), using the
generator's labels, behind a damage gate tuned as above. The verdict is a loss at both scales.
Generated-text exact match, 5-seed means:

| | 1k held | 1k hard | 1k T2 new / old | 5k held | 5k hard | 5k T2 new / old |
| --- | ---: | ---: | :---: | ---: | ---: | :---: |
| Embedding + latest-value dedup, gated | 74.7 | 31.1 | 74.4 / 0.1 | 68.6 | 46.4 | 68.7 / 0.5 |
| Embedding + latest-value dedup, ungated | 77.6 | 57.2 | 74.4 / 0.1 | 70.0 | 56.1 | 68.7 / 0.5 |
| Embedding + "most recent wins" instruction, gated | 51.4 | 20.6 | 26.5 / 29.0 | 59.9 | 28.7 | 39.9 / 35.4 |
| Memory (Float-Delta) | 49.8 | 43.5 | 67.9 / 9.2 | 47.3 | 44.5 | 62.8 / 10.3 |

On corrections the dedup arm leads by 6.5 and 5.9 points; the memory trails in 9 of 10 seeds. The memory's +12.4-point lead on hard paraphrases at 1k comes from the gate, which blocks
many low-overlap questions. Against the ungated retriever the memory is 13.6 points behind, and at
5k the gated difference is −1.9. Against the "most recent wins" instruction (secondary contrast)
the memory wins by 41.3 / 22.9 points on corrections and 22.9 / 15.8 on hard paraphrases. The
memory adds no prompt tokens and measures zero KL without a gate on prose read before any prose
is streamed in (after a prose stream it does not; see Limitations); the dedup arm adds about 13
tokens, and the gates tuned at 1k exceed the damage budget at 5k (KL 0.0128).

Most of the memory's 21–25-point deficit on plain recall is one failure. On invented dogs' names
at 1k it reaches 85% first-token but 17% generated-text recall, because the read adds the answer
direction at every decoded position and repeats or garbles later tokens. An exploratory variant
that reads only at the first position gains about 2 points on corrections but drops whole-name
recall to 0%, as the model invents the rest. Decoding multi-token values is unsolved here.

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
forgetting; Transformer-Patcher (Huang et al., 2023, arXiv 2301.09785) adds trained neurons for
sequential edits, and WISE (Wang et al., 2024, arXiv 2405.14768) adds a side memory with a router.
Weight-editing methods such as ROME (Meng et al., 2022, arXiv 2202.05262) and MEMIT (Meng et al.,
2022, arXiv 2210.07229) instead change the model itself. Injecting a retrieved answer at the
output follows kNN-LM (Khandelwal et al., ICLR 2020, arXiv 1911.00172). The read, a sharpened
similarity followed by a high-temperature softmax over stored patterns, is a dense associative
memory / modern Hopfield read (Krotov & Hopfield, 2016, arXiv 1606.01164; Ramsauer et al., 2020,
arXiv 2008.02217). The per-coordinate spike updates follow Sigma-Delta coding of activation
changes (O'Connor & Welling, 2016, arXiv 1611.02024), and the binary baseline is FlyHash
(Dasgupta, Stevens & Navlakha, Science 358:793, 2017). The prompt-based baselines belong to the
in-context editing of IKE (Zheng et al., 2023, arXiv 2305.12740) and to MeLLo, the memory-based
editor introduced with the MQuAKE benchmark (Zhong et al., 2023, arXiv 2305.14795).

**Recent editors with a gated key-value memory.** NeuralDB (Fei et al., 2025, arXiv 2507.18028)
represents edited facts as a neural key-value database: keys are averaged activations for the
subject at one layer, values are residual vectors optimised per fact, and a cosine threshold
decides whether a query reads an entry. It edits up to 100,000 facts on ZsRE and CounterFact.
MEMOIR (Wang et al., 2025, arXiv 2506.07899) writes edits into a residual memory module,
confining each edit to its own sparse subset of parameters and matching activation patterns at
inference to decide which edits apply. HoReN (Fang et al., 2026, arXiv 2605.08143) wraps one MLP
layer with a codebook that grows online as edits arrive; its entries are also Hopfield patterns,
retrieved by angular similarity and refined by damped Hopfield dynamics, a read close to ours.
EngramEdit (Cai et al., 2026, arXiv 2610.10533) updates the shared n-gram embeddings of a
conditional-memory model so that an edited fact comes out across wordings. All four report
locality (specificity) on standard editing benchmarks, where we have not measured.

**Concurrent work on memory for frozen models.** Three recent preprints attach a memory to a
frozen model without changing its weights.
* Prometheus Mind (Wind, 2026, arXiv 2601.15324) extracts facts from input text with trained
  adapters and stores them in a table read through an attention key and value near the top of
  Qwen3-4B. Its stored value is the answer token's unembedding row, as ours is. It reports no
  correction mechanism, no locality test and no comparison with outside methods.
* Told Once (Washburn, 2026, Zenodo, doi:10.5281/zenodo.24231887) adds one entry per name to the
  built-in n-gram lookup memory of DeepSeek-V4.1-Flash, solving each entry's value by
  Gauss–Newton steps, and gates the entry by the kind of question asked. It reports replies on
  questions about untold names identical to the unedited model's.
* Ordo-M (Gavrilov, writing as Gavery, 2026, alphaXiv:
  https://www.alphaxiv.org/abs/2608.ordo-m-sparse-memory-frozen-model) grafts per-entity value
  slots, addressed by a deterministic function of the entity's name, onto a frozen Qwen3-8B. The
  slots are trained by gradient, a parameter-free per-token gate decides where the memory
  speaks, and the implementation is not released. Overwriting 50 of 500 facts leaves 0% old
  answers and no damage to the other 450, where ours leave 8–17% stale answers; the author notes
  that these new values were ones the base model already preferred. Ordo-M meets two of our
  failures as well: its memory raises perplexity on prose that mentions a stored entity, and on
  a real documentation domain it stays below lexical and hybrid retrieval.

**What this report adds.** No new mechanism. One slot per fact (GRACE), the Hopfield-style read
(HoReN), writes from text into a frozen model's memory with the unembedding row as value
(Prometheus Mind) and read-time gates (GRACE, NeuralDB, MEMOIR, Told Once) all exist. What we add
is measurement: pre-registered comparisons with in-context and retrieval baselines on the same
synthetic worlds, with damage-matched gates, which the memory mostly loses. We have not compared
against GRACE, WISE, Larimar, NeuralDB, MEMOIR, HoReN or the three concurrent works on a standard
editing benchmark, and our synthetic world cannot be scored on theirs.

## 6. Limitations

* **Synthetic world.** 240 people and three relations per seed, 720 templated facts, mostly closed
  answer sets (eight single-token choices for city and job), one sentence per fact. The memory is
  a learned lookup keyed on the model's own states; it does not compose or reason over stored
  facts.
* **Scoring decides the comparison.** First-token free scoring favours the memory. Under
  constrained scoring, retrieval wins at 1.5B, the oracle wins at 270M, and the memory's +7.9
  over gated BM25 at 270M is not significant (Section 4).
* **Neutrality and locality fail when the gate opens.** The gate keys on the subject alone.
  * *Unstored relations:* asked about a stored person's unstored relation, the gate opens on
    97–99% of queries. Gemma 3 270M then answers with one of that person's stored values 93% of
    the time (Qwen2.5-1.5B 32% for closed relations, 75% for name relations). Seven
    pre-registered gates tried to close this; none held once the question wording changed
    (Section 6b).
  * *Prose that mentions a stored person:* 12–16% of the next eight-token continuations contain a
    stored answer, against ≤ 0.2% for an invented name.
  * *After the T3 stream:* unrelated prose shows KL 0.11–0.57.
  * *Why:* the read renormalises over every matching slot, so an open gate injects a
    full-strength value. The low T4 KL holds only before any prose is streamed in, where the gate
    stays shut. The 270M evaluation lands at KL 0.0010, above the 0.0005 calibration bar.
  * *Results:* `results/f7/`.
* **Writes are supervised.** Each fact is written with its answer token and position; only prose
  goes through the unsupervised surprise-gated path, and the noise guard is a caller-enabled mode
  with its own parameters.
* **Spiking adds nothing measurable.** Scalar-PESP matches Spike-PESP on all three models. A
  guarded delta rule matches it on both Gemma models. Ternary codes cost 4.5 points on Gemma 3
  270M and 12.2 on Gemma 3 1B.
* **The noise guard counts repeats.** It accepts whichever statement is repeated more, true or
  false.
* **Corrections.** The correction edge over newest-first retrieval holds on Gemma 3 270M but not
  on Qwen2.5-1.5B.
* **Scale and KeyNet.** Recall drops with scale and instruction tuning in our three backbones, and
  we cannot separate the two. The Gemma 3 270M numbers use an earlier KeyNet recipe; the packaged
  recipe gives 4–5 points less on that model.
* **Multi-token answers do not decode.** First-token recall of invented names is 76–85%, but
  generated-text recall is 16–18%; reading only at the first position does not help (see the
  [F8–F10 addendum](#6a-follow-up-addendum-f8f10-multi-token-answers-and-relation-gating)).
* **Retrieval with dedup wins on corrections.** Embedding retrieval that keeps the latest
  statement per subject and relation leads by 6–7 points on generated text.
* **Overwrites leave stale answers** for 8–17% of facts (9–10% on generated text in the larger
  worlds).
* **Capacity.** The default cap is 8,192 slots (`max_slots`); the 5,001-fact worlds needed 8,510
  and ran with the cap raised to 16,384. Natural-language streams are untested.

## 6a. Follow-up Addendum (F8–F10): Multi-Token Answers and Relation Gating

Three pre-registered follow-up experiments evaluated multi-token decoding fixes and relation-scoped gating on Qwen2.5-1.5B-Instruct (F4d 1k-fact worlds, generated-text exact match, tuning world 200 and scoring worlds 0–4 on mac2):

* **F8 (`chain_bias`, multi-token answers fixed; relation leaks worsened):** Locking the step-0 slot's stored token chain and applying a next-token logit bias (`b = 32`) lifts invented dog-name EM from 12.6% to 67.4% (matching 67.5% first-token accuracy, gap closure 1.00, Holm `p < 1e-4`), with T1 held 73.6%, T1 hard 57.9%, T2 new 69.8%, and pre-T3 T4 KL = 0. However, because the subject-only gate opens on 98.4–98.5% of unstored-relation probes for stored people, chain copying amplifies unstored-relation leaks from 46.1% / 30.1% (floor) to 57.3% (closed) and 81.1% (name), with T4 KL after the T3 prose stream at 0.368.
* **F9 (`cb_rk`, closed-relation leaks fixed; name leaks & prose damage open — FAIL):** Gating step-0 chain locks with a trained linear relation key (`cos(W r_q, W r_slot) >= 0.309`, 1,536 → 128 trained on 3 stored + 14 other relation types disjoint from all 9 probe relations) cuts closed-relation leaks from 57.3% to 6.8% (tying gated embedding at 7.3% and BM25 at 8.0%) while preserving recall (73.4% held, 55.4% hard, 69.4% T2 new; dog EM 85.0% / 42.3%). Name-relation leaks remain at 68.3% (sister 73%, teacher 71%, nickname 61%; vs 20.0% embedding / 23.9% BM25) and T4 KL after T3 is halved to 0.184 (still ~60× above 0.003).
* **F10 (exact relation tags, stopped at world 200):** Requiring an exact nearest-prototype tag match between question and slot rejects 29% of held stored questions on world 200 and drops T1 hard by 3.2 points (55.5% → 52.3%, exceeding the 2-point margin), leaving no admissible threshold setting (`cb_tag` collapses to `chain_bias`). Exploratory diagnostics across worlds 0–4 show 82.3% of unseen name probes (sister 97.2%, teacher 78.2%, nickname 71.4%) map onto the `pet` prototype and 19% of dog-name slots are mis-tagged, confirming the residual-stream relation key cannot separate unseen name relations.

## 6b. Follow-up Addendum (F11–F12f): Read-Time Gates Across Phrasings

Seven more pre-registered studies (same model and 1k-fact worlds, generated-text exact match) tried to stop the unstored-relation leaks that F8–F9 left open without giving up recall. Each had to keep name and closed-relation leaks at or below the no-memory floor, keep T1 held, T1 hard and T2 new within 3 pts of `chain_bias`, and keep T4 KL ≤ 0.003 before the prose stream; from F12d on, the gate also had to hold on question phrasings never seen in tuning, written blind.

* **F11 — storage-side "sleep" unlearning (FAIL at tuning world 200):** An offline phase reshaped each slot's stored relation code. The codes moved (mean dog-slot drift down to cos −0.46), but the dog-vs-name separation never beat AUC 0.748, and every setting leaked names at **70.0–83.0%** against the no-memory floor's **31.3%**.
* **F12 — surface-form relation gate (FAIL, closed at world 200):** Gating on a relation signal taken from the question's wording still leaked names at **65.0–77.7%** against a floor of **29.3%**.
* **F12b — relation-dispatched gate (FAIL by 0.03 pts):** A label-free dispatcher sends each winning slot to the nearest of 17 relation prototypes; dog-name slots are then thresholded on the surface-form score and all others on the F9 relation key. On scoring worlds 0–4 this cut the name leak from **80.1% to 11.1%** (floor 29.5%) and the closed leak from **57.0% to 0.5%**, the first gate in the line to meet the leak levels, but T1 hard recall fell **3.03** pts against a 3.0 limit, almost all in dog names.
* **F12c — same gate, picked with a recall margin (PASS on familiar phrasing only):** With thresholds picked on world 200 under a 1-pt recall margin and a dog-name cap, the gate passed leaks, retention and the pre-stream KL budget on fresh worlds 5–9 (name leak **16.3%** vs floor 30.0%, closed **1.1%**, T1 held −0.23). On a world whose questions used **new phrasing**, leaks stayed near zero but **retention fell 23–28 pts**. KL after the prose stream stayed at 0.039–0.084 against a 0.003 bar.
* **F12d — prototypes refit over three phrasings (FAIL at checkpoint):** Fitting the dispatcher across three tuning phrasings left routing at **0.920** on one tuning world (bar 0.95); no gate was run.
* **F12e — all 17 prototypes refit, scored on blind held-out phrasings (FAIL):** On four template sets written blind (8 worlds), routing fell to **0.820–0.940** on five worlds and T1 hard dropped **6.4** pts (dog names **−14.6**). The leak levels passed only because joint tuning pushed the gate nearly open: closed leak **31.1%** against F12c's 1.1%.
* **F12f — dispatch space mean-centred (FAIL at checkpoint):** Removing the shared direction of the dispatch codes (its norm is 0.43 of the unit codes) made routing worse on the tuning worlds, **0.920 / 0.939** against 0.968 / 0.997 without it: that direction carried dog-name signal. Under a stop rule committed before it ran, this closed the line.

What the line shows:

* **No read-time gate held both leaks and recall once the question wording changed.** Picked on one phrasing, the gate rejects real facts asked in new words; picked across phrasings, it is pushed nearly open and leaks.
* **Routing fails on a handful of phrasings.** On the tuning worlds, every misrouted dog-name slot under five different dispatchers came from a single statement template per world; on one world, three dispatchers miss the identical 141 slots. Held-out misses were not broken down by template.
* **The memory still disturbs unrelated text after the prose stream.** T4 KL after T3 was never within the 0.003 budget in any study (gate arms 0.039–0.35); no read-time gate touches it.

**Practical consequence:** leaks on a stored person's unstored relations remain unsolved. Use the memory only for single-token answers to stored relations, and expect any gate's protection to hold only for question wordings like those it was tuned on.

## 7. Reproducibility

Every number above is in a JSON file under `results/`, produced by the commands in the README.
World generation is deterministic in the seed and tokenizer; calibration never reads an
evaluation seed; backbone revisions are pinned in `onlineslotdam/models.py`. Re-running the
packaged pipeline reproduces the published per-seed metrics exactly when given the same inputs
(Qwen2.5-1.5B from its original caches and KeyNets; Gemma 3 270M with the released KeyNet).
