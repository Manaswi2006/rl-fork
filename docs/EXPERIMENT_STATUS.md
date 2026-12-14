# Experiment status and interpretation

## Historical studies

The 200k reward-design and VLM outcome reports are imported unchanged from the pinned research source. Refer to their tables for per-arm seed counts, budgets, exclusions and reported findings.

## Extended 500k study

The completed design contains 60 primary runs: 4 tasks × 5 methods × 3 seeds. Extra-seed and Kaggle duplicate execution definitions are retained for provenance; they are not automatically counted as independent primary results. Do not select duplicate runs based on performance.

All 60 primary runs are reported complete: 38 on A100 and 22 on IIITD. The [final result ledger](../experimentation/results/stage500k/seed_results.csv) and [summary](../experimentation/results/stage500k/README.md) use the server outputs supplied by the researcher. Raw result.json, DONE markers, evaluation logs and model checkpoints remain on the servers and are not independently verified in this repository. Preserve them separately. 500k learning curves are pending export. The 500k macro success is 66.7% for Outcome Sparse, 25.0% for adapted CoRe, 16.7% for RRM only, 83.3% for Env Dense, and 66.7% for Env Sparse. No real-VLM online preference pilot or corrected-CoRe result is claimed.

## Methodological controls

- The scripted teacher compares summed environment rewards over trajectory segments with symmetric 15% label noise. Noise is not a replacement for actual VLM judgement.
- Outcome Sparse uses a privileged per-step simulator success flag and a scripted RRM. Env Sparse is the control for whether RRM adds benefit.
- The adapted CoRe baseline preserves the original weighted FRM storage convention. Replay relabelling can apply (1-alpha) again to affected entries, so the effective structural weighting differs from Outcome Sparse. A corrected comparator is a proposed control, not a completed result here.
- Real Qwen episode verdicts were evaluated in the historical VLM study. The real-VLM pairwise preference code is offline only in this snapshot; online real-VLM RRM integration is not yet present.
- Offline generalisation of the verifier to unseen tasks is not evidence of successful policy learning on those tasks.
- Report each seed, sample-efficiency curves, final evaluation protocol, limitations and uncertainty. Do not conflate 100k exploratory pilots, 200k historical studies and the 500k extension.
