# Interpretation of the predeclared selection rule (written BEFORE any hybrid DEV result was computed)

Applies to `hybrid_predeclare.md` "Selection rule". Component-level DEV/TEST numbers of the single methods were already
known (reports 07, 12); no union/hybrid mask had been evaluated.

- "Best component" of a hybrid = the component with the higher DEV mean event-recall lift averaged over the families of
  that hybrid's track (ties: lower natural clean flag rate). Criteria (1)-(3) compare the hybrid with that component.
- (1) per-family event-recall lift (C29 `window_metrics`, lift over the clean twin) pooled over the DEV placements of that
  family; "gain >= +0.10 on >= 2 families" and "no family losing > 0.05" both vs the best component. Families with no
  effective rows in any DEV placement are skipped. Track T families = the 14 target-channel families (the 2 voltage-only
  controls are reported but excluded from the rule); Track V = the 18 predeclared scenarios (oblivious + honest), the
  adaptive family set is reported separately and excluded from the rule.
- (2) "clean-row FPR" = natural false-flag rate on all 25 raw windows x 3 clients (flags / rows), plus FPR on unchanged
  rows of the DEV windows; both must satisfy hybrid <= best component + 0.01.
- (3) knee = client-2 rows of windows 21-25 (C29 knee definition). Compare knee flag RATES (flags / rows) rather than the
  knee/non-knee ratio (undefined when a component never flags): hybrid knee flag rate <= max(1.5 x best component's,
  best component's + 0.01).
- Track V: Quantile/Consensus = OLENA-V2-ON-V (no LSTM) outputs; RCX8 = union of `rcx_evidence` gates (v, cs, wh); VG8 =
  current-speed gate; calibration = "as frozen LOSO" (primary). Track T: LVC = LOSO variant (LVC-C was rejected on DEV by
  W7 before this file: 601/400 false flags per 1000 clean rows).
- H9 and H10 are POLICIES on top of the H5T/H7T flag sets (they differ in what is rewritten, not in what is flagged), so
  they are screened on detection exactly as their flag union and differ only in the repair/forecast stage.
