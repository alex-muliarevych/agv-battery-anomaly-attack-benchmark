# Result: median-filtered voltage reconstruction (post hoc, exploratory)

Plan written before the run: `PLAN.md`. Code: `src/agv_fl_security/correction/explore_vfilter.py`
(`python -m agv_fl_security.correction.explore_vfilter`, step 8 of `scripts/reproduce.sh`).

**Validation.** Recomputing ungated reconstruction (`VREC`) from the saved Stage A arrays reproduced the saved outputs
exactly, and the published Stage D correction errors of `VREC`, `C31` and `QUANT` and the published clean-series figures
of `VREC` to within 1e-16 (`validation.json`).

| Policy | Error, 16 battery-level types | Error, 2 voltage-spike types | Error, 3 persistent voltage faults | Error on the other rows | Clean rows changed per 1000 | Clean series, end of discharge (client 2, windows 21-25): changed per 1000 |
|---|---|---|---|---|---|---|
| `QUANT` | 2.728 | 0.017 | 0.011 | 0.010 | 11.8 | (published) |
| `C31` (Combined policy) | 0.321 | 0.017 | 2.928 | 0.010 | 11.8 | (published) |
| `VREC` | 0.019 | 26.906 | 3.026 | 0.022 | 7.5 | 14.0 |
| `VFILT15` | 0.214 | 0.206 | 2.961 | 0.216 | 194.8 | 271.7 |

Errors are mean absolute errors in battery levels, pooled over the types of each group (`correction_by_type.csv` has
every type). The trailing median removes the sensitivity of ungated reconstruction to voltage spikes, but it lags behind
each legitimate step of the battery level, so it changes about one valid sample in five. Its error on the battery-level
types (0.19-0.62 per type) exceeds that of `VREC` on every type and that of `C31` on 7 of 16 types. Persistent voltage
faults propagate into the level under every voltage-based policy.

Because the final confirmation set had been evaluated before, this comparison is exploratory and is not confirmatory
evidence; the verdicts of the frozen protocol are unchanged.
