# Completed 500k comparison

60 primary runs = 4 MetaWorld tasks × 5 methods × 3 seeds, 500,000 environment steps each (30 million training steps), with 50 final evaluation episodes per seed. A100: 38 runs; IIITD: 22 runs. No Kaggle duplicates or proposed follow-up pilots are included.

| Method | Button | Hammer | Dial | Peg | Macro mean |
|---|---:|---:|---:|---:|---:|
| outcome_sparse | 100.0 ± 0.0 | 66.7 ± 57.7 | 100.0 ± 0.0 | 0.0 ± 0.0 | 66.7 |
| core | 33.3 ± 57.7 | 33.3 ± 57.7 | 33.3 ± 57.7 | 0.0 ± 0.0 | 25.0 |
| rrm_only | 33.3 ± 57.7 | 0.0 ± 0.0 | 33.3 ± 57.7 | 0.0 ± 0.0 | 16.7 |
| env_dense | 100.0 ± 0.0 | 100.0 ± 0.0 | 33.3 ± 57.7 | 100.0 ± 0.0 | 83.3 |
| env_sparse | 100.0 ± 0.0 | 66.7 ± 57.7 | 100.0 ± 0.0 | 0.0 ± 0.0 | 66.7 |

Values are final success rate (%), mean ± sample SD across three training seeds. Macro mean weights the four tasks equally. SD describes variation across training seeds, not an episode-level confidence interval. With n=3 and bimodal outcomes, zero SD is not evidence of certainty.

## Data

- [All 60 seed-level results](seed_results.csv): final success, true environment return, wall time and server.
- [20 seed-averaged method/task cells](seed_averaged.csv): mean and sample SD for all three metrics.
- [Recompute summaries and final plots](../../../scripts/report_500k.py).

The ledger is transcribed from the user-provided server final-result outputs (10–11 December 2026), including the two previously cropped CoRe Peg results. Most return/time values were printed to two decimal places; those two Peg entries retain the reported JSON precision. Raw result.json, train.csv and eval.csv files are not included yet; the ledger is not an independent audit of those files. Historical 200k curves are available in [figures](../../figures/) and must not be relabelled 500k.

## Interpretation

Outcome Sparse improves descriptive macro final success by 41.7 percentage points over adapted CoRe (66.7 vs 25.0), but matches Env Sparse in every task at the mean level. Dense reward is best in macro final success (83.3%). On Peg, only Env Dense succeeds. Therefore final success does not establish the incremental benefit of RRM; checkpoint curves and sample-efficiency metrics are needed. All comparisons are exploratory and small-seed. Actual VLM preferences were not used for the 500k study; the scripted RRM uses privileged simulator-reward labels with 15% symmetric noise. The FRM replay-weighting issue is unresolved in these results. See [limitations](../../../docs/EXPERIMENT_STATUS.md) and the separate [real-VLM outcome study](../../reports/VLM_OUTCOME_REPORT.md).
