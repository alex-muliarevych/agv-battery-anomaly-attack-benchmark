"""Constants of the V20.9 notebook cleaning pipeline (Change 18). Values are copied from the notebook's configuration
block and asserted against the real source by ``tests/test_olena18_parity.py`` when the notebook is available.

The notebook is NEVER imported or executed (module level code mounts Drive and writes to the archive folder).
"""
NOTEBOOK_SHA256 = "fe4bd4ada093a29c792f01b251f448901b78f09c6982a7e04867a74472ecffea"
NOTEBOOK_NAME = "V20_9_Resumable_Federated_LSTM.ipynb"

WINDOW_SIZE = 40
TRAIN_RATIO = 0.80
RANDOM_SEED = 42

LOCAL_VARIANCE_WINDOW = 51
LOCAL_VARIANCE_MIN_PERIODS = 10
LOCAL_VARIANCE_SIGMA = 3.0
VARIANCE_SEVERITY_FULL = 6.0
VARIANCE_ALPHA_GRID = (0.20, 0.35, 0.50, 0.65, 0.75, 0.85)
MIN_CALIBRATION_PRECISION = 0.50
THRESHOLD_GRID_SIZE = 40
MIN_METHOD_WEIGHT = 0.025
WEIGHT_TEMPERATURE = 1.5
CALIBRATION_SCENARIOS = 4
DETECTOR_MIN_CALIBRATION_F1 = 0.10
RECOVERY_MASK_RATIO = 0.05
RECOVERY_RANDOM_SEED = 123

DETECTION_METHODS = ["shesd", "lof", "dbscan", "iqr", "zscore", "isolation_forest", "local_variance"]
RECOVERY_METHODS = ["linear", "time", "polynomial", "spline", "pchip", "rolling_median", "moving_average",
                    "exponential", "median_smoothing", "gaussian"]
BINARY_METHODS = [m for m in DETECTION_METHODS if m != "local_variance"]
