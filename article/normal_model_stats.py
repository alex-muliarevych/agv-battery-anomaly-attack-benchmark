"""Statistics of the normal-behaviour model (Section 2.1.1 of the article) from the clean battery level and cell voltage.

Per session (client): Pearson correlation of level and voltage, share of consecutive equal samples, longest constant
run, and the residual e_t = y_t - rint(a v_t + b) of the model with the leave-one-session-out calibration of the
Voltage Cross-Check (change30-final-v2/our_methods/lvc/calibration.csv). The clean series are rebuilt by
scripts/regenerate_overlays.py from the public dataset.

Run after scripts/regenerate_overlays.py:  python article/normal_model_stats.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CLEAN = REPO / "research_artifacts/olena-new-benchmark/r1-20261122/synthetic_overlays/_clean_reference.npz"
CAL = REPO / "research_artifacts/olena-new-benchmark/change30-final-v2/our_methods/lvc/calibration.csv"
OUT = Path(__file__).resolve().parent / "generated" / "normal_model_stats.csv"
LOW_VOLTAGE_MV = 38000  # end of the discharge in client 2, excluded from the calibration


def longest_run(y: np.ndarray) -> int:
    change = np.flatnonzero(np.diff(y) != 0)
    edges = np.concatenate(([-1], change, [len(y) - 1]))
    return int(np.diff(edges).max())


z = np.load(CLEAN)
cal = pd.read_csv(CAL)
cal = cal[cal.variant == "LVC"].set_index("client")
rows = []
for c in (1, 2, 3):
    y, v = z["signals"][c - 1], z["voltages"][c - 1]
    a, b = cal.loc[c, "a"], cal.loc[c, "b"]
    fit = v >= LOW_VOLTAGE_MV
    rows.append({"client": c, "rows": len(y), "pearson_level_voltage": np.corrcoef(v, y)[0, 1],
                 "share_equal_consecutive": float(np.mean(np.diff(y) == 0)), "longest_constant_run": longest_run(y),
                 "share_residual_zero": float(np.mean(y == np.rint(a * v + b))),
                 "sd_unrounded_residual": float(np.std((y - a * v - b)[fit])),
                 "slope_levels_per_mv": a, "intercept": b})
d = pd.DataFrame(rows)
d.to_csv(OUT, index=False, float_format="%.6g")
print(d.round(4).to_string(index=False))
print(f"Pearson {d.pearson_level_voltage.min():.4f}-{d.pearson_level_voltage.max():.4f}; "
      f"equal consecutive samples {100 * d.share_equal_consecutive.min():.0f}-{100 * d.share_equal_consecutive.max():.0f}%; "
      f"longest constant runs {d.longest_constant_run.min()}-{d.longest_constant_run.max()} samples; "
      f"residual zero on {100 * d.share_residual_zero.mean():.2f}% of the clean rows; "
      f"SD of the unrounded residual {d.sd_unrounded_residual.mean():.2f} levels")
