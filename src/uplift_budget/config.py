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
