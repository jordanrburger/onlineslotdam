# Re-running the baseline comparisons from the package

Both pre-registered baseline harnesses were re-run from this package (`onlineslotdam f4c`,
`onlineslotdam f4d`) on an Apple M-series laptop (MPS). The published files are in
[`../f4c2/`](../f4c2) and [`../f4d/`](../f4d); the re-run summaries and tuning files are here.

## First-token comparison (`onlineslotdam f4c`), same backend as the published run

* **Seed-200 tuning picks:** identical on both models for every retrieval arm (BM25 k=1, BM25
  k=3, dense k=3: chunking, b, layer, centring, order, gate statistic and threshold).
* **5-seed means:** every metric of every arm (T1 free and constrained, T2 new / old /
  untouched, T3, T4 KL) matches the published value; the largest difference is 0.00 points.
* **Pre-registered verdicts:** unchanged. Gemma 3 270M: memory wins on free recall. Qwen2.5-1.5B:
  inconclusive.

Selected arms, T1 held-out recall, first token, 5-seed mean (published / re-run):

| Arm | Gemma 3 270M free | Gemma 3 270M cons. | Qwen2.5-1.5B free | Qwen2.5-1.5B cons. |
| --- | ---: | ---: | ---: | ---: |
| BM25 top-3, gated | 58.9 / 58.9 | 77.6 / 77.6 | 74.6 / 74.6 | 87.2 / 87.2 |
| Exact-name oracle | 66.6 / 66.6 | 86.7 / 86.7 | 83.3 / 83.3 | 97.0 / 97.0 |
| Memory, float | 86.7 / 86.7 | 85.5 / 85.5 | 73.5 / 73.5 | 66.9 / 66.9 |
| Memory, ternary | 82.2 / 82.2 | 81.1 / 81.1 | 73.9 / 73.9 | 71.4 / 71.4 |

The Gemma 3 270M memory arms use the released KeyNets (`onlineslotdam import-keys`) and a fresh
`onlineslotdam tune`, whose chosen settings equal the published ones.

## Generated-text comparison (`onlineslotdam f4d`), a different backend from the published run

The published scores came from a CUDA T4 GPU; this re-run used MPS. It is a cross-backend check, not
an exact reproduction: greedy decoding can break near-ties differently on another backend.

* **Seed-200 tuning picks:** identical (bge-base with its query instruction, k = 1, chronological
  order, recency k = 3, and all four gate statistics and thresholds).
* **World construction:** the 1k tuning world and the shared story cache are identical token for
  token to the published caches.
* **5-seed means:** at 1k and 5k facts every arm and metric is within 0.83 points of the published
  mean. At 100 facts (16 corrected facts per seed) differences reach 2.5 points.
* **Pre-registered verdicts:** unchanged at both scales: LOSS against embedding retrieval with
  latest-value dedup, WIN against the gated "most recent wins" arm.

Primary contrast, memory minus gated dedup arm, points (published / re-run):

| Scale | T2 new value | T1 hard paraphrase |
| --- | ---: | ---: |
| 1k | −6.5 / −7.0 | +12.4 / +12.4 |
| 5k | −5.9 / −6.4 | −1.9 / −1.7 |
