"""Project-wide configuration, paths, and schema constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Rainfall.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Raw meteorological input features used for training and inference.
# Note: 'temparature' preserves the exact spelling from Rainfall.csv.
# 'day' is excluded from modeling because it only indexes day-of-month (1-31)
# without month/year context and carries negligible signal (r = 0.0103).
RAW_FEATURE_COLUMNS = [
    "pressure",
    "maxtemp",
    "temparature",
    "mintemp",
    "dewpoint",
    "humidity",
    "cloud",
    "sunshine",
    "winddirection",
    "windspeed",
]

ORIGINAL_BASELINE_FEATURES = [
    "cloud",
    "humidity",
    "sunshine",
    "windspeed",
    "dewpoint",
]

TARGET_COLUMN = "rainfall"
TARGET_MAPPING = {"no": 0, "yes": 1}
CLASS_LABELS = {0: "No Rainfall", 1: "Rainfall"}

# Reasonable physical/domain bounds for input validation.
FEATURE_BOUNDS = {
    "pressure": (850.0, 1100.0),
    "maxtemp": (-50.0, 60.0),
    "temparature": (-50.0, 60.0),
    "mintemp": (-60.0, 55.0),
    "dewpoint": (-60.0, 50.0),
    "humidity": (0.0, 100.0),
    "cloud": (0.0, 100.0),
    "sunshine": (0.0, 24.0),
    "winddirection": (0.0, 360.0),
    "windspeed": (0.0, 250.0),
}
