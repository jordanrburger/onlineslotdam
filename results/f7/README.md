# Follow-up checks: neutrality after streaming, locality, newest-first corrections, guard controls

Pre-registered follow-ups on the published worlds (seeds 0–4, tuning on seed 200 only). Statistics
are paired t-tests, Holm-corrected within each item. Scores are first-token and generated-text
(greedy, 8 tokens).

`summary_f7.json` holds the 5-seed means and tests for each item:

| Item | What it tests | Finding |
| --- | --- | --- |
| 1 | T4 KL on unrelated prose measured again after the T3 prose stream | Neutrality does not survive the stream: KL is 0.11–0.57. |
| 2a | Stored person, never-stored relation | The gate opens on 97–99% of queries, and a stored value often leaks into the answer. |
| 2b | Prose mentioning a stored person, against an invented name | KL, top-1 changes and stored-answer leaks are all far above the invented-name control. |
| 3 | Corrections against newest-first retrieval (newest statement per name, a "prefer the latest" instruction, supersede oracles) | The memory survives on Gemma 3 270M and fails on Qwen2.5-1.5B. |
| 4 | Guard controls | The guard counts repeats. Tested with 1 or 2 true restatements, 3 against 3 repeats, a distractor in a statement template, and a guarded delta rule. |
| 5 | Paired tests of constrained recall against gated BM25 | Qwen's deficit is significant. Gemma 3 270M's +7.9 lead is not. |
