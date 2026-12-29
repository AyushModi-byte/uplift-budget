from pathlib import Path

DATA_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
# The SHA-256 Hugging Face publishes as the file's LFS object id.
DATA_SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
EXPECTED_ROWS = 13_979_592

DATA_DIR = Path("data")
RAW_CSV = DATA_DIR / "raw" / "criteo-research-uplift-v2.1.csv.gz"
FULL_PARQUET = DATA_DIR / "criteo.parquet"
SAMPLE_PARQUET = DATA_DIR / "sample.parquet"
RESULTS_PATH = Path("results.json")

FEATURES = [f"f{i}" for i in range(12)]
BINARY_COLUMNS = ["treatment", "conversion", "visit", "exposure"]
OUTCOMES = ["conversion", "visit"]

SEED = 2026
SPLITS = ("train", "validation", "test")
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)
SAMPLE_FRACTION = 0.1
DUCKDB_MEMORY_LIMIT = "4GB"

# Edges of the stopping groups, as shares of the ranked population.
GROUP_EDGES = (0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0)
COST_RATIO_RANGE = (0.0001, 0.01)

MAX_TREATMENT_AUC = 0.51
MAX_ABS_SMD = 0.01

# LightGBM settings shared by the propensity, outcome and conversion models.
MODEL_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 1000,
    # Bagging makes the seed matter, so that refitting with several seeds measures model variance.
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "deterministic": True,
    "verbose": -1,
}
MAX_ROUNDS = 1000
EARLY_STOPPING_ROUNDS = 50
# Share of the model's training rows held out for early stopping.
EARLY_STOPPING_FRACTION = 0.1
# Guards the inverse weights; the measured propensity stays far inside these bounds.
PROPENSITY_CLIP = (0.01, 0.99)
MODEL_SEEDS = (2026, 2027, 2028)
# Seeded tie orders used to measure how much tie-breaking moves the results.
TIE_ORDERS = 20
# Evenly spaced budgets averaged by the Qini coefficient.
QINI_POINTS = 100
# Budget of the main comparison, fixed before any uplift model was run.
DECISION_BUDGET = 0.10
