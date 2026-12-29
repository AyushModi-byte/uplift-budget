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
# Cost of a contact over the value of a conversion: 0.1 to 10 per 1,000, ten points per decade.
COST_RATIOS = tuple(10 ** (k / 10 - 4) for k in range(21))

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
    # LightGBM is deterministic only for a fixed thread count; the saved results used 16.
    "num_threads": 16,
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
# Shares of the ranked population that may be contacted; each is a stopping-group edge.
BUDGETS = GROUP_EDGES[1:]
# Test plan, fixed before the test split is read (docs/DEVELOPMENT.md, Test plan).
MAIN_COST_RATIO = COST_RATIOS[10]
# Costs where the lower-bound and point rules stop at different groups on validation.
CAUTION_COST_RATIOS = (COST_RATIOS[7], COST_RATIOS[13], COST_RATIOS[19])
TOP_BUDGETS = (0.10, 0.20)
GAIN_SHARE_BUDGET = 0.20
# The refit is deterministic, so a rehearsal may differ from saved numbers only by float noise.
REHEARSAL_TOLERANCE = 1e-12
# Synthetic check of the stopping rules against a known true uplift.
SYNTHETIC_ROWS = 400_000
SYNTHETIC_SEEDS = tuple(range(10))
# Effect of one feature on the log-odds of treatment; 0 is a balanced test.
SYNTHETIC_CONFOUNDING = (0.0, 0.2)
