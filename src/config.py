from pathlib import Path

# ----- Path Settings -----
# Roots
_CONFIG_FILEPATH = Path(__file__).resolve()
SRC_ROOT = _CONFIG_FILEPATH.parent
PROJECT_ROOT = SRC_ROOT.parent

# Data Space
DATA_DIR = PROJECT_ROOT / "data"
MJLOG_DIR = DATA_DIR / "mjlogs"
JSON_LOG_DIR = DATA_DIR / "json_logs"
DB_DIR = DATA_DIR / "db"
ARTIFACTS_DIR = DATA_DIR / "artifacts"

MAHJONG_DB_PATH = DB_DIR / "mahjong.duckdb"
PROCESS_METRICS_PATH = ARTIFACTS_DIR / "process_metrics.parquet"

# Results Space
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_ANALYSIS_DIR = RESULTS_DIR / "analysis"
RESULTS_ANALYSIS_FIGURES_DIR = RESULTS_ANALYSIS_DIR / "figures"
RESULTS_ANALYSIS_TABLES_DIR = RESULTS_ANALYSIS_DIR / "tables"
RESULTS_ANALYSIS_SUMMARIES_DIR = RESULTS_ANALYSIS_DIR / "summaries"

PROCESS_METRICS_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "process_metrics_summary.json"

# ----- Execution Settings -----
NUM_PROCESSES = 16
SUBPROCESS_TIMEOUT = 60
CHUNK_SIZE = 100
DB_BATCH_SIZE = 1000

# ----- Analysis Settings -----
MIN_ROUNDS = 10000
