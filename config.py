from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Reviews.csv"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
ARTIFACTS = ROOT / "artifacts"
SEEDS = [42, 43, 44]
TEXT_COL = "Text"
SUMMARY_COL = "Summary"
RATING_COL = "Score"
PRODUCT_COL = "ProductId"
MAX_FEATURES = 50000
WORD2VEC_SIZE = 100
MAX_SENTENCES = 5
