# Exploratory comparison: median-filtered voltage reconstruction

Written before the computation. The final confirmation set has been evaluated and inspected before, so this comparison
is **post hoc and exploratory**; it is not confirmatory evidence and does not change the verdicts of the frozen protocol
(`../../protocols/CHANGE31_PROTOCOL.md`).

## Question

Does a simple robust filter of the voltage give ungated voltage reconstruction the protection against isolated voltage
spikes that the detection step of the Combined policy provides?

## Policies (no tuning)

| Name | Rows reconstructed | Voltage used |
|---|---|---|
| `VREC` (published) | every row with a plausible implied level | raw voltage |
| `VFILT15` (new) | every row with a plausible implied level | trailing median of the voltage over 15 samples (the window of the Voltage Cross-Check), within each 600-sample window |
| `C31` (published) | Combined policy | raw voltage on the rows flagged by the Voltage Cross-Check |
| `QUANT` (published) | Quantile Thresholding with the interpolation repair | none |

`VFILT15` uses the same reconstruction `clip(rint(a v + b), 0, 100)`, the same plausibility range (implied level in
[-2, 102]) and the same leave-one-session-out calibration (`a`, `b`) as `VREC`. The window length is not tuned.

## Data and metrics

- The point-wise Stage A arrays of the 63 scenarios of the final confirmation set (21 types x 3 clients, 5 windows
  each), produced by `scripts/reproduce.sh`; and the clean series (3 clients x 25 windows).
- Correction error per type, as in Stage D: summed absolute error on the evaluation rows from sample 30 on, divided by
  their number; evaluation rows are the corrupted level rows, or the corrupted voltage rows for voltage channel faults.
- Damage to uncorrupted rows: mean absolute error on the other rows of the same windows.
- Clean series: rows changed per 1000 and mean absolute error against the clean level, over all 45,000 rows and over
  the end of the discharge of client 2 (windows 21-25), the steepest legitimate level change of the data.

## Validation before any number is reported

Recomputing `VREC` from the saved arrays must reproduce the saved `VREC` outputs exactly, and the published Stage D
correction errors of `VREC`, `C31` and `QUANT`, and the published clean-series figures of `VREC`, must be reproduced.
Otherwise the run stops.
