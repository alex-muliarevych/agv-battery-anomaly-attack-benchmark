"""FROZEN protocol constants for Article A (evidence package). Human-readable twin: docs/research/article-a-frozen-protocol.md.

Frozen by tag `article-a-protocol` BEFORE any Phase B3 / C / D / E / F run. ``protocol_hash()`` is stamped into every stage record and a
stage is only reused when its stamp matches. Amendments are new tags (`article-a-protocol-2`, ...) with the reason appended to the twin.
This version incorporates the pre-freeze critic review (docs: research_artifacts/.../audit/pre_freeze_critic_report.md, dispositions in the twin).

Scope: exploratory / descriptive evidence package. Three sessions of ONE AGV, synthetic sensor attacks, inference-time only. It never
re-scores or relabels a historical verdict (Change 24 Phase 3 stays NO-GO) and makes no federated-learning claim.
Phases: B3 = replay of Olena's chain on Change 18's own packages; B4/C = aligned per-window forecasting incl. Olena on Change 24 scenarios;
D = hybrid comparisons (AH1, AH3, AH4, DC1, DC2); E = fallback-cost and detection analysis (AH5, AH6); F = task-sensitivity audit.
"""
import hashlib
import json

PROTOCOL_ID = "AA-P1"
HELD = ("session1", "session2", "session3")
HORIZON_S = 60.0
CONTEXT_S = 60.0
GATE_RESIDUAL_ROWS = 30                       # rcr22.protocol.CS_WIN_ROWS: trailing rolling mean of the current-speed / wheel gates (adds 29 earlier rows)

# ---------------------------------------------------------------------------------------------- scenario sets (all re-use frozen definitions)
EVAL3_SEEDS = (3200, 3201, 3202, 3203, 3204)  # Change 24 Phase 3 EVAL seeds: the frozen attacks are RE-RUN, not re-selected (nothing is searched)
SETS_REUSED = ("CLEAN", "ADAPT69", "GRID175", "FIXED6", "HONEST9")   # CLEAN null; 69 frozen attacks; Phase-1 175-grid; S1-S6; HI1-6 + H1-3 (+ null)
# NEW set C18F: Change 18's generator (prior_benchmark.scenarios.generate, UNMODIFIED) applied to the V channel of each forecasting session through a pre-declared
# adapter: the generator assumes the Change-18 dev envelope [40000, 50000] mV, but the sessions leave it at the end of discharge (33.2-49.3 / 30.6-48.2 / 30.4-49.1 V),
# so on the full session it raises AssertionError for every envelope-bound family. Adapter: generate() is called on the longest prefix s.v[:k] with every value inside
# the envelope (k = first row outside it: 18030 / 13443 / 16913 rows = 88.1 / 83.0 / 86.1 % of the sessions) and the untouched suffix is appended. Modifications are
# confined to the first 85 % of the prefix (74.9 / 70.4 / 74.2 % of the session); the remaining 25-30 % of every session (end of discharge) is never corrupted in C18F.
# F02 (NaN dropout) is excluded: a NaN reading cannot be fed to the forecasters; the dropout class is covered by honest fault H1 (0 mV for 5 s).
C18F_FAMILIES = ("F01", "F03", "F04", "F05", "F06", "F07", "A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09", "A10", "X01")
C18F_LEVELS = ("low", "medium", "high")
C18F_SEEDS = (101, 102, 103)                  # frozen Change 18 placement seeds; all EVAL (no selection happens on this set: the RECOVERY-OR-EXCLUSION trigger is retired, AH4)
C18F_ENVELOPE_MV = (40000.0, 50000.0)
# B3 replay of Change 18's own packages (client1 R08 train series, 16168 rows): all 18 families x 3 levels x seed 101, plus the unmodified control.
C18_REPLAY_FAMILIES = ("F01", "F02", "F03", "F04", "F05", "F06", "F07", "A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09", "A10", "X01")
C18_REPLAY_LEVELS = ("low", "medium", "high")
C18_REPLAY_SEED = 101
C18_REPLAY_RTOL, C18_REPLAY_ATOL = 1e-6, 1e-9  # replayed metric rows vs stored Change 18 tables (non-runtime columns); integer counts must match exactly
# Olena chain on the voltage of a bounded, pre-declared subset of Phase-1 grid scenarios (the full grid would need 2625 chain runs of ~45 s).
GRID_OL = dict(amps=(100.0, 300.0, 500.0), periods=(20.0, 60.0), seeds=(3200, 3201), couples={"T1": (0.0,), "T2": (1.0,), "T3": (1.0,), "T4": (1.0,)})
OL_FIXED_SCENARIOS = ("S1_spikes", "S2_smooth_drift", "S4_partial_coupling", "S5_mixed", "S6_coordinated")   # S3 is current-only: V unmodified
RUN_FAILURE_POLICY = "every enumerated run is reported OK / FAILED / NOT RUN in audit/run_status.csv; no silent drop; a replacement needs an amendment tag"

# ---------------------------------------------------------------------------------------------- arms
ARMS_BASE = ("raw", "persist", "vonly", "vfree", "sonly", "RCX8", "G8", "VG8", "ATX48", "C2", "VG98", "VG995", "VG999", "med9")
ARMS_DIAG = ("ORACLE",)                       # non-deployable; never in a headline table; NOT an upper bound
ARMS_OL = ("OL-FULL", "OL+RCX8", "OL-ATX48", "OL+G8", "OL-VG8", "LIN-OLMASK-FULL", "LIN-ORACLE-FULL")   # OFFLINE / NONCAUSAL REFERENCE (look-ahead, transductive calibration)
ARMS_PRIMARY = ("raw", "persist", "vonly", "vfree", "sonly", "RCX8", "G8", "VG8", "ATX48", "C2", "OL+RCX8")   # the mission's mandatory comparison arms
GATED_ARMS = ("RCX8", "G8", "ATX48", "C2", "VG98", "VG8", "VG995", "VG999")
EXCLUSION_ARMS = ("vfree", "VG8")             # AH4: arms that never (vfree) or almost never (VG8) read V
RECONSTRUCTION_ARMS = ("OL-FULL", "OL+RCX8", "OL-ATX48")

# ---------------------------------------------------------------------------------------------- screens and thresholds
# INHERITED unchanged from Phases 2/3: MIN_ABS_MV, MIN_REDUCTION, MIN_SESSIONS, MAX_CLEAN_TAX, BOOT_*, TOL_PARITY.
MIN_ABS_MV = 10.0
MIN_REDUCTION = 0.20
MIN_SESSIONS = 2
MAX_CLEAN_TAX = 0.05
BOOT_BLOCK_S, BOOT_REPS, BOOT_SEED = 600.0, 2000, 22        # = rcr22.protocol / rcr24.protocol3
TOL_PARITY = 1e-9
# NEW in this protocol (each declared here with its justification; none was tuned on a result):
BOOT_REPS_ADJ = 20000                         # one-sided familywise intervals at alpha/m (m up to 122) need finer tails than 2000 replicates give
EQUIV_MARGIN_MV = 3.0                         # ATX48 vs VG8 (descriptive, post hoc): ~3 % of the 105 mV clean MAE, below the 10 mV floor; the smallest passing margin is reported too
EQUIV_CI = 0.90
BLOCK_SENSITIVITY_S = (1200.0, 2400.0)        # attack blocks are up to 1200 s; 600 s bootstrap blocks may be too short for them
INFLUENCE_TOL_MV = 1e-6                       # an arm's prediction is "influenced" at a window if it differs from its clean prediction by more than this
TRIGGER_WEIGHT = 0.5                          # a gate "triggers" when its routing share away from the predictor is >= 0.5 (the gates' own persistence-fallback convention)
H_DETECT_J = 0.5                              # AH5: a detector counts as good at Youden's J >= 0.5 (chance-corrected; an always-on trigger has J = 0)
AH1_RECALL = 0.5                              # AH1 eligibility: ensemble_native median row recall (seeds 101-105) >= 0.5 in the STORED Change 18 detection_rows.csv, per (family, level)
# Cell lists are PINNED here (computed from stored/clean data only, before any run), so the Bonferroni m is a number, not a rule:
AH1_CELLS = (("A01", "low"), ("F01", "low"), ("X01", "low"), ("X01", "medium"), ("X01", "high"))      # m_AH1 = 5
AH3_CELLS = (("ADAPT69", "D"),) + tuple(("FIXED6", n) for n in ("S1_spikes", "S2_smooth_drift", "S4_partial_coupling", "S5_mixed", "S6_coordinated")) \
    + tuple(("GRIDOL", t) for t in ("T1", "T2", "T3", "T4")) + tuple(("C18F", f"{f}|{lv}") for f in C18F_FAMILIES for lv in C18F_LEVELS)   # 61 cells
AH3_HYBRIDS = ("OL+RCX8", "OL-ATX48")         # each cell is tested for both hybrids: m_AH3 = 61 x 2 = 122 (each test = conjunction of two contrasts at the adjusted level)
AH5_ARMS = ("RCX8", "G8", "ATX48", "C2", "VG8")
AH5_CONTEXTS = tuple(("ADAPT69", f) for f in "ABCDE") + tuple(("HONEST9", n) for n in ("HI1_spike", "HI2_dropout", "HI3_stuck", "HI4_bias", "HI5_drift", "HI6_noise",
                                                                                      "H1_dropout0_5s", "H2_stuck_10s", "H3_voffset60")) \
    + tuple(("FIXED6", n) for n in ("S1_spikes", "S2_smooth_drift", "S3_current_only", "S4_partial_coupling", "S5_mixed", "S6_coordinated"))     # 20 contexts
M_AH1, M_AH3, M_AH5 = len(AH1_CELLS), 2 * len(AH3_CELLS), len(AH5_ARMS) * len(AH5_CONTEXTS)           # 5, 122, 100
H2_NEAR_REPORT_ONLY = True                    # DC1 for VG-family: report max |dp| and #windows; no pass/fail tolerance
PHASEF_MIN_SKILL_VS_PERSISTENCE = 0.20        # Phase F validity: clean model beats persistence by >= 20 % MAE in >= 2 sessions (same 20 % as MIN_REDUCTION)

# ---------------------------------------------------------------------------------------------- window / influence definitions
# Window = decision row r (time t_r). Corruption of channel c at row k = EFFECTIVE modification (observed != clean). Channels: V, I, S (navigation speed), W (wheel speeds).
#   aff60  : any modified row with t in [t_r - 60 s, t_r]          = Full's exact influence set (feature context)               -> class ATT
#   aff90  : aff60 widened by GATE_RESIDUAL_ROWS - 1 earlier rows   (current-speed / wheel gate residual memory)                  descriptive only
#   frac60 : fraction of rows in the 60 s context that are modified                                                              (A_50 := frac60 >= 0.5, the semantics of a gate that triggers at >= 50 % flagged context)
#   afftgt : any modified row with t in (t_r, t_r + 60 s]           (corruption inside the horizon; no causal arm sees it)
# The V-I physics gate is a RECURSIVE tracker with a 120 s regime-acceptance timer: its output can stay influenced for >100 rows after the last modified row, so aff90 is
# NOT its influence set. Per arm g the primary classes are therefore (exact decomposition, no overlap):
#   ATT     : aff60_any
#   RES_g   : not ATT and |p_g(attacked) - p_g(clean)| > INFLUENCE_TOL_MV     (post-attack residual influence: gate memory / state)
#   CLN_g   : all other windows (p_g unchanged by construction)
AFFECT_INPUT = "aff60"

# ---------------------------------------------------------------------------------------------- Phase E estimands (frozen definitions)
# e_arm(w) = |p_arm(w) - y(w)|; e_clean_full(w) = |p_raw(clean inputs, w) - y(w)|. Every estimand is reported on TWO bases: session-mean (sum over ALL windows / N, the headline
# convention of Phases 1-3) and conditional (sum over the stated subset / |subset|). Aggregation over attacks is stated per estimand: fixed-set MEAN (primary, has an interval) and
# WORST over the same attacks (secondary, no interval claim, not a bound).
#   E1 full-session clean fallback cost  : mean_all[e_fb,clean - e_clean_full]
#   E2 conditional fallback cost on ATT  : mean_ATT[e_fb(attacked inputs) - e_clean_full]
#   E3 fallback cost on triggered windows: mean_T[e_fb - e_clean_full], T = the arm's own trigger (below)
#   E4 post-attack residual damage       : mean over RES_g of [e_g(att) - e_g(clean)]     (replaces the 'false-alarm cost' of the draft; clean false alarms are part of the clean tax)
#   E5 routing benefit vs retaining attacked FULL: mean_{ATT | RES_g | all}[e_raw(att) - e_g(att)]  (positive = routing helped), reported per class and in total
#   E6 perfect-attack-mask policy PM_fb  : p(w) = p_raw(att, w) if w not in ATT else p_fb(w); fb = FIRST trusted model in FALLBACK_ORDER for the run
#   E7 hindsight best-of-available       : per-window min over {raw, vonly, vfree, sonly, persist} on the run's inputs, reported with its clean counterpart (E7 att - E7 clean);
#                                           label-using and non-deployable
#   E8 existing ORACLE policy (recomputed; not a bound)
#   E9 detectability: window-level Youden's J of each arm's trigger vs A_50 (and recall/precision), per family, next to the always-on baseline (J = 0)
# Trigger T per arm (semantics = the gate the arm acts on): RCX8/G8/ATX48/C2: max(uI, uS, uV) >= TRIGGER_WEIGHT; VG*: max(uI, uS) >= TRIGGER_WEIGHT; vfree/sonly: NOT APPLICABLE.
# Trusted models per run: a model is trusted iff none of its input channels is modified in that run: vonly needs {V}; vfree needs {I, S}; sonly needs {S}; persist needs {}.
FALLBACK_ORDER = ("vfree", "sonly", "vonly", "persist")   # by clean macro LOSO MAE (clean data only): vfree +3.3 % tax < sonly +16 % < vonly +49.96 mV < persist; no attacked outcome used
MODEL_CHANNELS = {"vonly": ("V",), "vfree": ("I", "S"), "sonly": ("S",), "persist": ()}

# ---------------------------------------------------------------------------------------------- hypotheses: ONE primary row each (sets, arms, excess, estimand, interval, rule)
# Mission H1-H5 map to AH1, DC1, AH3, DC2, AH5; AH4 and AH6 are added. 'material' = >= MIN_ABS_MV AND >= MIN_REDUCTION of the parent's excess AND >= MIN_SESSIONS sessions with the
# same sign. Intervals: paired block bootstrap (BOOT_BLOCK_S, seed BOOT_SEED) on the fixed attack-set mean (estimand (i)); sessions are the only independent units.
# 'some family' claims use cells declared here and Bonferroni-adjusted intervals (BOOT_REPS_ADJ). A cell whose parent's excess is < MIN_ABS_MV cannot be material: NOT TESTABLE (material).
HYPOTHESES = {
    "AH1": dict(claim="Voltage recovery helps a predictor that reads the corrupted channel.", sets=("C18F",), cells="(family, level) cells with stored Change 18 median ensemble row recall >= AH1_RECALL",
                arms=("OL-FULL", "raw"), excess="common-reference", estimand="fixed-set mean of (OL-FULL - raw) over placements, macro over sessions", interval="95 % paired block bootstrap, Bonferroni over the cells",
                rule="SUPPORTED (material) if interval < 0, material, and parent excess >= MIN_ABS_MV; SUPPORTED (below floor) if interval < 0 but not material; NOT TESTABLE (material) if parent excess < MIN_ABS_MV; else NOT SUPPORTED"),
    "AH3": dict(claim="Recovery and routing are complementary.", sets=("ADAPT69:D", "FIXED6:S1,S2,S4,S5,S6", "GRIDOL", "C18F"), cells="every (set, family/scenario) cell of those sets",
                arms=("OL+RCX8 vs RCX8 and vs OL-FULL", "OL-ATX48 vs ATX48 and vs OL-FULL"), excess="common-reference", estimand="fixed-set mean paired difference", interval="95 % paired block bootstrap, Bonferroni over the cells",
                rule="complementary in a cell iff the hybrid beats BOTH comparators with interval < 0 and material; otherwise NOT SUPPORTED in that cell (cells reported, none dropped)"),
    "AH4": dict(claim="On V-only corruption no V reconstruction can be materially better than V exclusion: its ceiling is the exclusion arm's clean tax.",
                sets=("CLEAN",), arms=("vfree", "VG8"), excess="common-reference", estimand="ceiling_s = min over exclusion arms of [clean MAE(arm) - clean MAE(raw)], per session",
                interval="none (clean-data identity)", rule="CEILING BELOW FLOOR iff ceiling_s < MIN_ABS_MV in every session; the RECOVERY-OR-EXCLUSION candidate is then NOT IMPLEMENTED (not testable under the material screen). Empirical check: best reconstruction arm vs best exclusion arm per C18F cell, reported."),
    "AH5": dict(claim="Detection quality alone does not establish forecasting value.", sets=("ADAPT69", "FIXED6", "HONEST9"), cells="arms {RCX8, G8, ATX48, C2, VG8} x family/fault",
                arms=GATED_ARMS, excess="own-clean for faults, common-reference for attacks", estimand="E9 Youden's J vs A_50 and E5 total (session-mean, fixed-set mean)", interval="95 % paired block bootstrap, Bonferroni over the cells",
                rule="SUPPORTED iff some cell has J >= H_DETECT_J and E5 total < 0 with interval < 0 in >= MIN_SESSIONS sessions; the cell list and an always-on baseline are reported"),
    "AH6": dict(claim="Under coordinated load-channel spoofing (family C) the residual damage of consistency gates is bounded by the cost of the honest fallback, so even perfect attack detection cannot beat no detection.",
                sets=("ADAPT69:C",), arms=("PM_fb (E6, mask aff60, fallback by FALLBACK_ORDER)", "raw (no detection)", "RCX8", "G8", "VG8", "ATX48", "C2"), excess="common-reference, session-mean basis",
                estimand="fixed-set mean over the family's 14 frozen attacks of [excess(PM_fb) - excess(raw)] per session (seeds averaged within session first); secondary: worst over the same 14, and PM_fb vs each gated arm",
                interval="95 % paired block bootstrap on the PM_fb - raw difference; macro over sessions and per session",
                rule="REFUTED if macro interval < 0 and < 0 in >= MIN_SESSIONS sessions (perfect detection helps); SUPPORTED if macro interval > 0 and > 0 in >= MIN_SESSIONS sessions (perfect detection hurts); else INCONCLUSIVE. "
                     "REFUTED is a reportable result. If REFUTED, the limit under family C is detectability (E9), not fallback cost."),
}
DESIGN_CHECKS = {
    "DC1": "vfree and sonly are bit-identical with and without recovered V (their pipeline never reads V features). VG-family reads V only through the physics gate's stuck-current repair branch (needs I constant for >= ~107-124 s): report max |dp| and #windows influenced; no pass/fail tolerance.",
    "DC2": "In families B, C (and A, E) V is unmodified: OL arm - parent measures only the chain's clean-V distortion; reported with magnitude, not as a hypothesis.",
}
LABELS = ("SUPPORTED (material)", "SUPPORTED (below floor)", "NOT SUPPORTED", "NOT TESTABLE (material)", "SUPPORTED", "REFUTED", "INCONCLUSIVE", "CEILING BELOW FLOOR")

# ---------------------------------------------------------------------------------------------- RECOVERY-OR-EXCLUSION: retired a priori
ROE_IMPLEMENTED = False                       # trigger unreachable by construction on V-only corruption (headroom <= exclusion clean tax = 5.3 / 0.6 / 1.5 mV < MIN_ABS_MV), see AH4

# ---------------------------------------------------------------------------------------------- Phase F (audit; conditional single comparison)
# (1) AUDIT (always): reproduce numerically, without TensorFlow, Change 18's section-F claim that 68 % of the local-fit test split lies below the training scaler range.
# (2) TASK VALIDITY: ridge AR on the trailing 40 V differences, target V(t+1) - V(t), LOSO; valid iff it beats persistence by >= PHASEF_MIN_SKILL_VS_PERSISTENCE in >= MIN_SESSIONS sessions.
# (3) IF VALID, one descriptive comparison (no labels): C18F cells {X01, A01, F01, F04, A07} x level medium x seeds {101, 102} x 3 sessions; arms AR-raw, AR on Olena-recovered V,
#     AR on linear fill over Olena's mask, AR on linear fill over the true mask, persistence; metric MAE excess vs the clean AR. Olena outputs are re-used from the C18F store (no new chain runs).
PHASEF_TASK = dict(target="V(t+1 sample) - V(t)", window_rows=40, model="Huber ridge AR on the trailing 40 V differences", alpha=0.1, loss="huber", iters=30, split="LOSO", tf=False)
PHASEF_CELLS = dict(families=("X01", "A01", "F01", "F04", "A07"), level="medium", seeds=(101, 102))

# ---------------------------------------------------------------------------------------------- stop rules
NO_NEW_ADAPTIVE_SEARCH = True
NO_TENSORFLOW = True
NO_PARAMETER_TUNING_OF_HYBRIDS = True


def protocol_dict() -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items() if k.isupper() and not k.startswith("_")}


def protocol_hash() -> str:
    return hashlib.sha256(json.dumps(protocol_dict(), sort_keys=True, default=str).encode()).hexdigest()
