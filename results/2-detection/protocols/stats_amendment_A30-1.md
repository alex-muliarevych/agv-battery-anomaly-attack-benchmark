# Statistics amendment A30-1 (after Gate A blocking finding B1)

Finding (reviewer, `reviewer_reports/phase_a_review.md` item 5): the seeds are training replicates on the SAME data
windows, but the earlier bootstrap resampled windows independently within each seed, shrinking the window variance
(~1/3) and producing over-narrow CIs. Replacement, used for ALL Change 30 CIs from now on (old CIs kept only in
`*_naive` columns for transparency):

Estimator: mean of the paired per-cell quantity d[s, c, w] (seed s, client c, window w; e.g. MSE difference or ratio
numerator/denominator handled as ratio of means) over the included cells.
Bootstrap (2000 draws, `numpy.random.default_rng(30030)`):
1. draw seeds with replacement from the available seeds (n = number of seeds);
2. for EACH client independently (clients = fixed strata, one AGV), draw windows by a circular moving-block bootstrap
   over that client's ordered window index (block length L = 3; enough blocks to cover the client's window count, then
   truncate) — ONE window draw per client per replicate, SHARED by all drawn seeds;
3. recompute the estimator on the resampled (seed, client, window) cells; percentile 95 % CI.
For ratios (e.g. MSE ratio to the clean run, damage ratios): ratio of resampled means (numerator and denominator drawn
jointly). With 2–3 seeds and one AGV the CIs remain conditional on these sessions and optimistic; "CI excludes 0" is
reported as descriptive, never as a population claim. Implementation: `src/agv_fl_security/detection/stats_blocks.py`
(`block_boot_ci(df, value_cols, seed_col, client_col, window_col, ...)`), unit-tested.
