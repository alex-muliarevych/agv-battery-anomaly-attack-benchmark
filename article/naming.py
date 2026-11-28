"""Single source of the human-readable names used in every table, figure and text of the article.

Olena's detectors keep exactly the names of her Tables 4-5. Our detector is the "Voltage Cross-Check" (renamed from
the level-voltage consistency check, whose abbreviation was easily confused with her LVCC). The routed correction of
the extended experiment is the "Combined" policy. Internal codes of the experiment outputs (the keys below) appear only
in this file and in the CSV inputs.
"""
from __future__ import annotations

# Detectors: code or notebook name -> manuscript name (her Table 4 names for her methods)
DETECTOR = {
    "Quantile Thresholding": "Quantile Thresholding",
    "Median / MAD": "Median/MAD",
    "AR": "AR",
    "Local-Vol Corridor Consensus": "LVCC",
    "Isolation Forest": "Isolation Forest",
    "Robust Dyn-Dur": "Robust Dyn-Dur",
    "NMS": "NMS",
    "Adaptive Trend-Deriv-Var": "Adaptive TDV",
    "LVC": "Voltage Cross-Check",
    "QUANT": "Quantile Thresholding",
    "CONS": "LVCC",
    "UNION_QL": "Flag union: Quantile Thresholding or Voltage Cross-Check",
}
CROSS_CHECK = "Voltage Cross-Check"
UNION = "Flag union: Quantile Thresholding or Voltage Cross-Check"

# Correction policies (internal codes) -> manuscript names; detector -> correction operator
POLICY = {
    "RAW": "No correction",
    "CONS": "LVCC → interpolation repair",
    "QUANT": "Quantile Thresholding → interpolation repair",
    "LVCR": "Voltage Cross-Check → voltage reconstruction",
    "C31": "Combined (Quantile Thresholding + Voltage Cross-Check)",
    "VREC": "Voltage reconstruction of all rows",
    "ORACLE": "Oracle (true corrupted rows) → interpolation repair",
}
POLICY_TEX = {k: v.replace("→", "$\\to$") for k, v in POLICY.items()}

# Anomaly families (generator keys) -> labels; categories follow Section 2.1 of the manuscript
FAMILY = {
    "spike_a3": "Spike ±3", "spike_a8": "Spike ±8", "dropout_0": "Dropout to 0",
    "step_p5": "Step ±5", "offset_p2": "Offset +2", "drift_p4": "Drift 0→+4",
    "missing_30": "Missing 30", "missing_120": "Missing 120", "stuck_60": "Stuck 60", "stuck_300": "Stuck 300",
    "noise_sd1": "Noise sd 1", "noise_sd2": "Noise sd 2", "osc_a2p20": "Oscillation", "replay_l2w": "Replay",
    "mixed_step_spike": "Step + spike", "mixed_drift_dropout": "Drift + dropout",
    "volt_5000": "Voltage spikes ±5000 mV", "volt_10000": "Voltage spikes ±10000 mV",
    "volt_step_1150": "Voltage step", "volt_offset_460": "Voltage offset", "volt_drift_920": "Voltage drift",
}
FAMILY_TEX = {k: v.replace("±", "$\\pm$").replace("→", "$\\to$") for k, v in FAMILY.items()}

CATEGORY = {
    "Short-term": ["spike_a3", "spike_a8", "dropout_0"],
    "Long-term: level shift": ["step_p5", "offset_p2", "drift_p4"],
    "Long-term: held value": ["missing_30", "missing_120", "stuck_60", "stuck_300"],
    "Long-term: noise, oscillation, replay": ["noise_sd1", "noise_sd2", "osc_a2p20", "replay_l2w"],
    "Combined": ["mixed_step_spike", "mixed_drift_dropout"],
}
SINGLE14 = [f for c, fs in CATEGORY.items() if c != "Combined" for f in fs]

# One colour for the single-channel detectors; the Voltage Cross-Check in the red of the voltage-based policies
DETECTOR_COLOR = "#2a78d6"
COLOR = {m: DETECTOR_COLOR for m in ("Quantile Thresholding", "Median/MAD", "AR", "LVCC", "Isolation Forest",
                                     "Robust Dyn-Dur", "NMS", "Adaptive TDV")}
COLOR[CROSS_CHECK] = "#c0392b"
POLICY_COLOR = {"RAW": "lightgray", "CONS": "seagreen", "QUANT": "slategray", "LVCR": "#f1948a", "C31": "#c0392b",
                "VREC": "#7b241c", "ORACLE": "#d4ac0d"}
