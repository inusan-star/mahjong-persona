import os
from pathlib import Path

# ==================================================
# Path Settings.
# ==================================================
# Roots
_CONFIG_FILEPATH = Path(__file__).resolve()
SRC_ROOT = _CONFIG_FILEPATH.parent
PROJECT_ROOT = SRC_ROOT.parent

# Data Directories
DATA_DIR = PROJECT_ROOT / "data"
META_DIR = DATA_DIR / "meta"
MJLOG_DIR = DATA_DIR / "mjlogs"
JSON_LOG_DIR = DATA_DIR / "json_logs"
DB_DIR = DATA_DIR / "db"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
RAW_DIR = DATA_DIR / "raw"
DATASET_DIR = DATA_DIR / "dataset"
BASE_DATASET_DIR = DATASET_DIR / "base"
FINETUNE_DATASET_DIR = DATASET_DIR / "finetune"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
MATCHES_DIR = DATA_DIR / "matches"

# Data Files
MJLOG_LIST_PATH = META_DIR / "mjlog_list_{year}.txt"
MAHJONG_DB_PATH = DB_DIR / "mahjong.duckdb"
MATCHES_DB_PATH = DB_DIR / "matches.duckdb"
PROCESS_METRICS_PATH = ARTIFACTS_DIR / "process_metrics.parquet"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
PCA_MODEL_PATH = ARTIFACTS_DIR / "pca_model.pkl"
PCA_FEATURES_PATH = ARTIFACTS_DIR / "pca_features.parquet"
GMM_MODEL_PATH = ARTIFACTS_DIR / "gmm_model.pkl"
CLUSTERING_FEATURES_PATH = ARTIFACTS_DIR / "clustering_features.parquet"
PLAYER_STATS_PATH = RAW_DIR / "player_stats.csv"
GAME_ACTION_HISTOGRAMS_PATH = ARTIFACTS_DIR / "game_action_histograms.npz"
BASE_SPLIT_GAMES_PATH = BASE_DATASET_DIR / "split_games.parquet"
BASE_DATASET_METADATA_PATH = BASE_DATASET_DIR / "metadata.json"
FINETUNE_SPLIT_GAMES_PATH = FINETUNE_DATASET_DIR / "split_games.parquet"
FINETUNE_DATASET_METADATA_PATH = FINETUNE_DATASET_DIR / "metadata.json"
SHARD_FILE_NAME = "{name}_{shard_index:03d}.npy"
BASE_CHECKPOINT_PATH = CHECKPOINTS_DIR / "base.pt"
FINETUNE_CHECKPOINT_PATH = CHECKPOINTS_DIR / "finetune_{method}" / "{persona_id}.pt"
IMITATION_GAME_LOSSES_PATH = ARTIFACTS_DIR / "imitation_game_losses.parquet"
MATCH_SCHEDULE_PATH = MATCHES_DIR / "{target}" / "schedule.parquet"
MATCH_CHUNK_PATH = MATCHES_DIR / "{target}" / "{method}" / "{chunk_name}.jsonl.gz"

# Results Directories
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_ANALYSIS_DIR = RESULTS_DIR / "analysis"
RESULTS_ANALYSIS_SUMMARIES_DIR = RESULTS_ANALYSIS_DIR / "summaries"
RESULTS_ANALYSIS_TABLES_DIR = RESULTS_ANALYSIS_DIR / "tables"
RESULTS_ANALYSIS_FIGURES_DIR = RESULTS_ANALYSIS_DIR / "figures"
RESULTS_DATA_DIR = RESULTS_DIR / "data"
RESULTS_DATA_SUMMARIES_DIR = RESULTS_DATA_DIR / "summaries"
RESULTS_DATA_TABLES_DIR = RESULTS_DATA_DIR / "tables"
RESULTS_DATA_FIGURES_DIR = RESULTS_DATA_DIR / "figures"
RESULTS_MODEL_DIR = RESULTS_DIR / "model"
RESULTS_MODEL_SUMMARIES_DIR = RESULTS_MODEL_DIR / "summaries"
RESULTS_MODEL_TABLES_DIR = RESULTS_MODEL_DIR / "tables"
RESULTS_MODEL_FIGURES_DIR = RESULTS_MODEL_DIR / "figures"
RESULTS_MATCH_DIR = RESULTS_DIR / "match"
RESULTS_MATCH_SUMMARIES_DIR = RESULTS_MATCH_DIR / "summaries"
RESULTS_EVALUATION_DIR = RESULTS_DIR / "evaluation"
RESULTS_IMITATION_DIR = RESULTS_EVALUATION_DIR / "imitation"
RESULTS_IMITATION_SUMMARIES_DIR = RESULTS_IMITATION_DIR / "summaries"
RESULTS_IMITATION_TABLES_DIR = RESULTS_IMITATION_DIR / "tables"
RESULTS_IMITATION_FIGURES_DIR = RESULTS_IMITATION_DIR / "figures"
RESULTS_REPRODUCTION_DIR = RESULTS_EVALUATION_DIR / "reproduction"
RESULTS_REPRODUCTION_SUMMARIES_DIR = RESULTS_REPRODUCTION_DIR / "summaries"
RESULTS_REPRODUCTION_TABLES_DIR = RESULTS_REPRODUCTION_DIR / "tables"
RESULTS_REPRODUCTION_FIGURES_DIR = RESULTS_REPRODUCTION_DIR / "figures"
RESULTS_SKILL_DIR = RESULTS_EVALUATION_DIR / "skill"
RESULTS_SKILL_SUMMARIES_DIR = RESULTS_SKILL_DIR / "summaries"
RESULTS_SKILL_TABLES_DIR = RESULTS_SKILL_DIR / "tables"
RESULTS_SKILL_FIGURES_DIR = RESULTS_SKILL_DIR / "figures"
RESULTS_CASE_DIR = RESULTS_EVALUATION_DIR / "case"
RESULTS_CASE_SUMMARIES_DIR = RESULTS_CASE_DIR / "summaries"
RESULTS_CASE_TABLES_DIR = RESULTS_CASE_DIR / "tables"
RESULTS_CASE_FIGURES_DIR = RESULTS_CASE_DIR / "figures"

# Analysis Summaries
PROCESS_METRICS_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "process_metrics_summary.json"
PCA_FEATURES_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "pca_features_summary.json"
CLUSTERING_FEATURES_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "clustering_features_summary.json"
CLUSTER_STRENGTH_SIGNIFICANCE_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "cluster_strength_significance_summary.json"
EXTERNAL_PLAYER_MAPPING_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "external_player_mapping_summary.json"
TARGET_PERSONAS_SUMMARY_PATH = RESULTS_ANALYSIS_SUMMARIES_DIR / "target_personas_summary.json"

# Analysis Tables
PROCESS_METRICS_DESCRIPTION_PATH = RESULTS_ANALYSIS_TABLES_DIR / "process_metrics_description.csv"
VOLUME_FILTERING_STATS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "volume_filtering_stats.csv"
PCA_VARIANCE_STATS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "pca_variance_stats.csv"
PCA_FACTOR_LOADINGS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "pca_factor_loadings.csv"
GMM_EVALUATION_STATS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "gmm_evaluation_stats.csv"
GMM_CLUSTER_CENTERS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "gmm_cluster_centers.csv"
GMM_CLUSTER_ORIGINAL_METRICS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "gmm_cluster_original_metrics.csv"
CLUSTER_STRENGTH_STATS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "cluster_strength_stats.csv"
CLUSTER_MATCHUP_STATS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "cluster_matchup_stats.csv"
EXTERNAL_PLAYER_CLUSTER_ASSIGNMENTS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "external_player_cluster_assignments.csv"
EXTERNAL_PLAYER_PERIOD_CLUSTER_DISTRIBUTION_PATH = RESULTS_ANALYSIS_TABLES_DIR / "external_player_period_cluster_distribution.csv"
EXTERNAL_PLAYER_CLUSTER_STABILITY_PATH = RESULTS_ANALYSIS_TABLES_DIR / "external_player_cluster_stability.csv"
TARGET_PERSONAS_PATH = RESULTS_ANALYSIS_TABLES_DIR / "target_personas.csv"

# Analysis Figures
VOLUME_FILTERING_STATS_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "volume_filtering_stats_plot.pdf"
PCA_VARIANCE_STATS_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "pca_variance_stats_plot.pdf"
PCA_FACTOR_LOADINGS_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "pca_factor_loadings_plot.pdf"
GMM_EVALUATION_STATS_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "gmm_evaluation_stats_plot.pdf"
GMM_CLUSTERS_SCATTER_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "gmm_clusters_scatter_plot.pdf"
GMM_CLUSTER_ORIGINAL_METRICS_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "gmm_cluster_original_metrics_plot.pdf"
CLUSTER_STRENGTH_RANK_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "cluster_strength_rank_plot.pdf"
CLUSTER_STRENGTH_SCORE_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "cluster_strength_score_plot.pdf"
CLUSTER_MATCHUP_RANK_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "cluster_matchup_rank_plot.pdf"
CLUSTER_MATCHUP_SCORE_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "cluster_matchup_score_plot.pdf"
EXTERNAL_PLAYER_CLUSTER_ASSIGNMENTS_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "external_player_cluster_assignments_plot.pdf"
EXTERNAL_PLAYER_PERIOD_CLUSTER_DISTRIBUTION_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "external_player_period_cluster_distribution_plot.pdf"
EXTERNAL_PLAYER_CLUSTER_STABILITY_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "external_player_cluster_stability_plot.pdf"
TARGET_PERSONAS_PLOT_PATH = RESULTS_ANALYSIS_FIGURES_DIR / "target_personas_plot.pdf"

# Data Summaries
BASE_DATASET_SUMMARY_PATH = RESULTS_DATA_SUMMARIES_DIR / "base_dataset_summary.json"
FINETUNE_DATASET_SUMMARY_PATH = RESULTS_DATA_SUMMARIES_DIR / "finetune_dataset_summary.json"

# Data Tables
BASE_DATASET_ACTION_DISTRIBUTION_PATH = RESULTS_DATA_TABLES_DIR / "base_dataset_action_distribution.csv"
BASE_DATASET_CATEGORY_DISTRIBUTION_PATH = RESULTS_DATA_TABLES_DIR / "base_dataset_category_distribution.csv"
FINETUNE_DATASET_STATS_PATH = RESULTS_DATA_TABLES_DIR / "finetune_dataset_stats.csv"
FINETUNE_DATASET_CATEGORY_DISTRIBUTION_PATH = RESULTS_DATA_TABLES_DIR / "finetune_dataset_category_distribution.csv"

# Data Figures
BASE_DATASET_ACTION_DISTRIBUTION_PLOT_PATH = RESULTS_DATA_FIGURES_DIR / "base_dataset_action_distribution_plot.pdf"
BASE_DATASET_CATEGORY_DISTRIBUTION_PLOT_PATH = RESULTS_DATA_FIGURES_DIR / "base_dataset_category_distribution_plot.pdf"
FINETUNE_DATASET_CATEGORY_DISTRIBUTION_PLOT_PATH = RESULTS_DATA_FIGURES_DIR / "finetune_dataset_category_distribution_plot.pdf"
FINETUNE_DATASET_SAMPLE_COUNT_PLOT_PATH = RESULTS_DATA_FIGURES_DIR / "finetune_dataset_sample_count_plot.pdf"
FINETUNE_DATASET_DEVIATION_PLOT_PATH = RESULTS_DATA_FIGURES_DIR / "finetune_dataset_deviation_plot.pdf"

# Model Summaries
BASE_TRAINING_SUMMARY_PATH = RESULTS_MODEL_SUMMARIES_DIR / "base_training_summary.json"
FINETUNE_TRAINING_SUMMARY_PATH = RESULTS_MODEL_SUMMARIES_DIR / "finetune_{method}_training_summary.json"

# Model Tables
BASE_TRAINING_HISTORY_PATH = RESULTS_MODEL_TABLES_DIR / "base_training_history.csv"
BASE_TRAINING_ACTION_ACCURACY_PATH = RESULTS_MODEL_TABLES_DIR / "base_training_action_accuracy.csv"
BASE_TRAINING_CATEGORY_ACCURACY_PATH = RESULTS_MODEL_TABLES_DIR / "base_training_category_accuracy.csv"
FINETUNE_TRAINING_HISTORY_PATH = RESULTS_MODEL_TABLES_DIR / "finetune_{method}_training_history.csv"
FINETUNE_TRAINING_STATS_PATH = RESULTS_MODEL_TABLES_DIR / "finetune_{method}_training_stats.csv"
FINETUNE_TRAINING_CATEGORY_ACCURACY_PATH = RESULTS_MODEL_TABLES_DIR / "finetune_{method}_training_category_accuracy.csv"

# Model Figures
BASE_TRAINING_LOSS_HISTORY_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "base_training_loss_history_plot.pdf"
BASE_TRAINING_ACCURACY_HISTORY_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "base_training_accuracy_history_plot.pdf"
BASE_TRAINING_ACTION_ACCURACY_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "base_training_action_accuracy_plot.pdf"
BASE_TRAINING_CATEGORY_ACCURACY_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "base_training_category_accuracy_plot.pdf"
FINETUNE_TRAINING_LOSS_HISTORY_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "finetune_training_loss_history_plot.pdf"
FINETUNE_TRAINING_ACCURACY_HISTORY_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "finetune_training_accuracy_history_plot.pdf"
FINETUNE_TRAINING_ACCURACY_SCATTER_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "finetune_training_accuracy_scatter_plot.pdf"
FINETUNE_TRAINING_BEST_EPOCH_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "finetune_training_best_epoch_plot.pdf"
FINETUNE_TRAINING_CATEGORY_ACCURACY_PLOT_PATH = RESULTS_MODEL_FIGURES_DIR / "finetune_training_category_accuracy_plot.pdf"

# Match Summaries
MATCH_SUMMARY_PATH = RESULTS_MATCH_SUMMARIES_DIR / "{target}_match_summary.json"

# Imitation Summaries
IMITATION_SUMMARY_PATH = RESULTS_IMITATION_SUMMARIES_DIR / "imitation_summary.json"

# Imitation Tables
IMITATION_PERSONA_STATS_PATH = RESULTS_IMITATION_TABLES_DIR / "imitation_persona_stats.csv"
IMITATION_CATEGORY_ACCURACY_PATH = RESULTS_IMITATION_TABLES_DIR / "imitation_category_accuracy.csv"
IMITATION_CROSS_PERSONA_PERPLEXITY_PATH = RESULTS_IMITATION_TABLES_DIR / "imitation_cross_persona_perplexity.csv"
IMITATION_MODEL_COMPARISON_PATH = RESULTS_IMITATION_TABLES_DIR / "imitation_model_comparison.csv"
IMITATION_STYLOMETRY_ACCURACY_PATH = RESULTS_IMITATION_TABLES_DIR / "imitation_stylometry_accuracy.csv"
IMITATION_RANDOM_STYLOMETRY_ACCURACY_PATH = RESULTS_IMITATION_TABLES_DIR / "imitation_random_stylometry_accuracy.csv"

# Imitation Figures
IMITATION_CROSS_PERSONA_PERPLEXITY_PLOT_PATH = RESULTS_IMITATION_FIGURES_DIR / "{method}_imitation_cross_persona_perplexity_plot.pdf"
IMITATION_MODEL_COMPARISON_PLOT_PATH = RESULTS_IMITATION_FIGURES_DIR / "imitation_model_comparison_plot.pdf"
IMITATION_STYLOMETRY_ACCURACY_PLOT_PATH = RESULTS_IMITATION_FIGURES_DIR / "imitation_stylometry_accuracy_plot.pdf"

# Reproduction Summaries
REPRODUCTION_SUMMARY_PATH = RESULTS_REPRODUCTION_SUMMARIES_DIR / "reproduction_summary.json"

# Reproduction Tables
REPRODUCTION_HUMAN_METRICS_PATH = RESULTS_REPRODUCTION_TABLES_DIR / "reproduction_human_metrics.csv"
REPRODUCTION_AGENT_METRICS_PATH = RESULTS_REPRODUCTION_TABLES_DIR / "reproduction_agent_metrics.csv"
REPRODUCTION_METRIC_STATS_PATH = RESULTS_REPRODUCTION_TABLES_DIR / "reproduction_metric_stats.csv"
REPRODUCTION_RANDOM_METRIC_STATS_PATH = RESULTS_REPRODUCTION_TABLES_DIR / "reproduction_random_metric_stats.csv"
REPRODUCTION_STYLE_DISTANCE_PATH = RESULTS_REPRODUCTION_TABLES_DIR / "reproduction_style_distance.csv"
REPRODUCTION_ENVIRONMENT_SHIFT_PATH = RESULTS_REPRODUCTION_TABLES_DIR / "reproduction_environment_shift.csv"
REPRODUCTION_CLUSTER_AGREEMENT_PATH = RESULTS_REPRODUCTION_TABLES_DIR / "reproduction_cluster_agreement.csv"

# Reproduction Figures
REPRODUCTION_METRIC_SCATTER_PLOT_PATH = RESULTS_REPRODUCTION_FIGURES_DIR / "{match}_{method}_reproduction_metric_scatter_plot.pdf"
REPRODUCTION_STYLE_SPACE_PLOT_PATH = RESULTS_REPRODUCTION_FIGURES_DIR / "{match}_{method}_reproduction_style_space_plot.pdf"
REPRODUCTION_SPREAD_RATIO_PLOT_PATH = RESULTS_REPRODUCTION_FIGURES_DIR / "reproduction_spread_ratio_plot.pdf"
REPRODUCTION_STYLE_DISTANCE_PLOT_PATH = RESULTS_REPRODUCTION_FIGURES_DIR / "reproduction_style_distance_plot.pdf"
REPRODUCTION_CLUSTER_AGREEMENT_PLOT_PATH = RESULTS_REPRODUCTION_FIGURES_DIR / "reproduction_cluster_agreement_plot.pdf"

# Skill Summaries
SKILL_SUMMARY_PATH = RESULTS_SKILL_SUMMARIES_DIR / "skill_summary.json"

# Skill Tables
SKILL_HUMAN_STRENGTH_PATH = RESULTS_SKILL_TABLES_DIR / "skill_human_strength.csv"
SKILL_AGENT_STRENGTH_PATH = RESULTS_SKILL_TABLES_DIR / "skill_agent_strength.csv"
SKILL_STRENGTH_STATS_PATH = RESULTS_SKILL_TABLES_DIR / "skill_strength_stats.csv"
SKILL_PARTIAL_STRENGTH_STATS_PATH = RESULTS_SKILL_TABLES_DIR / "skill_partial_strength_stats.csv"
SKILL_RANDOM_STRENGTH_STATS_PATH = RESULTS_SKILL_TABLES_DIR / "skill_random_strength_stats.csv"
SKILL_RANDOM_PARTIAL_STRENGTH_STATS_PATH = RESULTS_SKILL_TABLES_DIR / "skill_random_partial_strength_stats.csv"

# Skill Figures
SKILL_STRENGTH_SCATTER_PLOT_PATH = RESULTS_SKILL_FIGURES_DIR / "{match}_{method}_skill_strength_scatter_plot.pdf"

# Case Summaries
CASE_SUMMARY_PATH = RESULTS_CASE_SUMMARIES_DIR / "case_summary.json"

# Case Tables
CASE_DECISION_DIFFERENCE_PATH = RESULTS_CASE_TABLES_DIR / "case_decision_difference.csv"

# Case Figures
CASE_DECISION_DIFFERENCE_PLOT_PATH = RESULTS_CASE_FIGURES_DIR / "{persona_id}_case_decision_difference_plot.pdf"
CASE_STYLE_RADAR_PLOT_PATH = RESULTS_CASE_FIGURES_DIR / "{persona_id}_case_style_radar_plot.pdf"

# ==================================================
# Execution Settings.
# ==================================================
RANDOM_SEED = 42
NUM_PROCESSES = 16
SUBPROCESS_TIMEOUT = 60
CHUNK_SIZE = 100
DB_BATCH_SIZE = 1_000

# ==================================================
# Analysis Settings.
# ==================================================
MIN_ROUNDS_THRESHOLD = 10_000
OPTIMAL_PCA_COMPONENTS = 2
MIN_GMM_COMPONENTS = 2
MAX_GMM_COMPONENTS = 10
NUM_PURE_PER_CLUSTER = 10
NUM_HYBRID_PER_PAIR = 5
NUM_RANDOM = 30
PROCESS_METRICS_MAPPING = {
    "call_rate": "Call Rate",
    "riichi_rate": "Riichi Rate",
    "win_rate": "Win Rate",
    "deal_in_rate": "Deal-in Rate",
    "avg_win_score": "Average Win Score",
    "avg_deal_in_score": "Average Deal-in Score",
}
PROCESS_METRICS_COLS = list(PROCESS_METRICS_MAPPING.keys())

# ==================================================
# Dataset Settings.
# ==================================================
NUM_ACTIONS = 180
DECISION_KEY_DTYPE = [
    ("game_index", "int32"),
    ("round_index", "uint8"),
    ("decision_index", "uint16"),
    ("seat_index", "uint8"),
]
SHARD_SIZE = 1_000_000
BASE_SPLIT_SAMPLES = {
    "train": 60_000_000,
    "valid": 3_000_000,
    "test": 3_000_000,
}
FINETUNE_GAMES_PER_PERSONA = 900
FINETUNE_SPLIT_RATIOS = {
    "train": 7,
    "valid": 1,
    "test": 1,
}
ACTION_CATEGORY_RANGES = {
    "discard": (0, 37),
    "tsumogiri": (37, 74),
    "chi": (74, 104),
    "pon": (104, 141),
    "kan": (141, 175),
    "tsumo": (175, 176),
    "ron": (176, 177),
    "riichi": (177, 178),
    "abortive_draw_nine_terminals": (178, 179),
    "pass": (179, 180),
}
TILE_ACTION_RANGES = {
    "discard": [(0, 34, list(range(34))), (34, 37, [4, 13, 22])],
    "tsumogiri": [(37, 71, list(range(34))), (71, 74, [4, 13, 22])],
    "chi": [
        (74, 95, [suit * 9 + number for suit in range(3) for number in range(7)]),
        (95, 104, [suit * 9 + number for suit in range(3) for number in range(2, 5)]),
    ],
    "pon": [(104, 138, list(range(34))), (138, 141, [4, 13, 22])],
    "kan": [(141, 175, list(range(34)))],
}
TILE_TYPE_NAMES = [f"{number}{suit}" for suit in "mps" for number in range(1, 10)] + ["E", "S", "W", "N", "Wh", "Gr", "Rd"]

# ==================================================
# Model Settings.
# ==================================================
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
MODEL_DIM = 512
NUM_HEADS = 8
NUM_LAYERS = 6
FFN_DIM = 2_048
DROPOUT = 0.1
LORA_RANK = 8
LORA_ALPHA = 16
BATCH_SIZE = 512
BASE_LEARNING_RATE = 3e-4
FINETUNE_LEARNING_RATES = {
    "full": BASE_LEARNING_RATE / 10,
    "lora": BASE_LEARNING_RATE,
}
FINETUNE_METHODS_MAPPING = {
    "full": "Full Fine-tuning",
    "lora": "LoRA",
}
WEIGHT_DECAY = 0.01
GRADIENT_CLIP_NORM = 1.0
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 5

# ==================================================
# Match Settings.
# ==================================================
MATCH_TARGETS_MAPPING = {
    "base_opponent": "Base-opponent Match",
    "league": "League Match",
}
MATCH_PLAYER_IDS = [f"player_{seat_index}" for seat_index in range(4)]
MATCH_GAMES_PER_AGENT = 10_000
MATCH_NUM_WORKERS = 24
MATCH_WORKER_CHECK_INTERVAL = 60
MATCH_GRAPH_BATCH_STEP = 16
MATCH_GRAPH_MAX_BATCH_SIZE = 256

# ==================================================
# Evaluation Settings.
# ==================================================
EVALUATION_BATCH_SIZE = 4_096
STYLOMETRY_GAME_COUNTS = [1, 2, 5, 10, 20, 50, 100]
BOOTSTRAP_RESAMPLES = 10_000
SPLIT_HALF_ITERATIONS = 1_000
STRENGTH_METRICS_MAPPING = {
    "avg_rank": "Average Rank",
    "avg_score": "Average Final Score",
}
