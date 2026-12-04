# Embedding retrieval with latest-value dedup (generated-text scoring)

A pre-registered comparison on Qwen2.5-1.5B-Instruct:
- synthetic worlds of 102, 1,002 and 5,001 facts;
- tuned on seed 200 at the 1k scale, scored on seeds 0–4.

Every arm is scored by exact match of the generated text. The `1st-tok` columns give first-token
recall for comparison.

Arm names in `summary_f4d.md` and `summary_f4d.json`:

| Arm | Meaning |
| --- | --- |
| `base` | question alone |
| `exact_name` | every sentence containing the person's name, chronological (name oracle) |
| `bm25_k3` | BM25 top-3 sentences |
| `emb_k` | bge-base sentence encoder with its query instruction, top-1 sentence |
| `emb_supersede_oracle` | `emb_k` over a corpus keeping only the latest statement per (person, relation) |
| `emb_recency` | encoder top-3 in chronological order, with an instruction that the later statement is correct |
| `*_gated` | the same arm behind a top-score gate tuned to mean KL ≤ 0.003 on unrelated prose |
| `slot_float` | OnlineSlotDAM Float-Delta, published settings, read at every decoded position |
| `slot_float_readonce` | exploratory: memory read only at the first decoded position |

Probes:

| Probe | What it measures |
| --- | --- |
| `T1 held` | recall on held-out templates |
| `T1 hard` | recall on paraphrases that share no content word with any template |
| `T2 new / old / unt` | after one correction: new value, stale value, untouched facts |
| `T3` | recall after a 16k-token prose stream |
| `T4 KL` | mean KL on unrelated prose |

The 100- and 5k-fact scales reuse the 1k tuning unchanged.
