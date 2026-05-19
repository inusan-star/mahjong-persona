import os
from pathlib import Path

# ----- Path Settings -----
_CONFIG_FILEPATH = Path(__file__).resolve()
SRC_ROOT = _CONFIG_FILEPATH.parent
PROJECT_ROOT = SRC_ROOT.parent

DATA_DIR = PROJECT_ROOT / "data"
MJLOG_DIR = DATA_DIR / "mjlogs"
JSON_LOG_DIR = DATA_DIR / "json_logs"
DB_DIR = DATA_DIR / "db"

DB_PATH = DB_DIR / "mahjong.duckdb"

# ----- Execution Settings -----
NUM_PROCESSES = os.cpu_count()
SUBPROCESS_TIMEOUT = 60
DB_BATCH_SIZE = 1000
