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
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
PCA_MODEL_PATH = ARTIFACTS_DIR / "pca_model.pkl"
PCA_FEATURES_PATH = ARTIFACTS_DIR / "pca_features.parquet"
GMM_MODEL_PATH = ARTIFACTS_DIR / "gmm_model.pkl"
CLUSTERING_FEATURES_PATH = ARTIFACTS_DIR / "clustering_features.parquet"

# Results Space
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_ANALYSIS_DIR = RESULTS_DIR / "analysis"
RESULTS_ANALYSIS_SUMMARIES_DIR = RESULTS_ANALYSIS_DIR / "summaries"
RESULTS_ANALYSIS_TABLES_DIR = RESULTS_ANALYSIS_DIR / "tables"
RESULTS_ANALYSIS_FIGURES_DIR = RESULTS_ANALYSIS_DIR / "figures"

PROCESS_METRICS_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "process_metrics_summary.json"
PROCESS_METRICS_DESCRIPTION_PATH = RESULTS_ANALYSIS_TABLES_DIR / "process_metrics_description.csv"
VOLUME_FILTERING_STATS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "volume_filtering_stats.csv"
PCA_FEATURES_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "pca_features_summary.json"
PCA_VARIANCE_STATS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "pca_variance_stats.csv"
PCA_FACTOR_LOADINGS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "pca_factor_loadings.csv"
CLUSTERING_FEATURES_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "clustering_features_summary.json"
GMM_EVALUATION_STATS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "gmm_evaluation_stats.csv"
GMM_CLUSTER_CENTERS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "gmm_cluster_centers.csv"
GMM_CLUSTER_ORIGINAL_METRICS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "gmm_cluster_original_metrics.csv"

# ----- Execution Settings -----
RANDOM_SEED = 42
NUM_PROCESSES = 16
SUBPROCESS_TIMEOUT = 60
CHUNK_SIZE = 100
DB_BATCH_SIZE = 1000

# ----- Analysis Settings -----
PROCESS_METRICS_COLS = [
    "call_rate",
    "riichi_rate",
    "win_rate",
    "deal_in_rate",
    "avg_win_score",
    "avg_deal_in_score",
]
MIN_ROUNDS_THRESHOLD = 10000
OPTIMAL_PCA_COMPONENTS = 2
MIN_GMM_COMPONENTS = 2
MAX_GMM_COMPONENTS = 10
