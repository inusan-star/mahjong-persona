import json
import logging

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

import src.config as config
import src.db.db_query as query
import src.utils as utils


def evaluate_cluster_strength(conn: duckdb.DuckDBPyConnection) -> dict:
    """Evaluate statistical significance for cluster strength."""
    logging.info("Evaluating statistical significance for cluster strength...")

    # Fetch raw ranks and scores.
    df_ranks = query.fetch_cluster_ranks_scores(conn)

    # Average ranks and scores for each player.
    df_players = df_ranks.groupby(["cluster_id", "player_name"]).agg(
        game_count=("rank", "size"), rank=("rank", "mean"), final_score=("final_score", "mean")
    )
    cluster_ids = sorted(df_players.index.get_level_values("cluster_id").unique())
    summary: dict = {}

    for metric in ["rank", "final_score"]:
        groups = [df_players.loc[cid] for cid in cluster_ids]

        # Perform One-Way ANOVA over players.
        f_statistic, p_value = stats.f_oneway(*[group[metric].to_numpy() for group in groups])

        # Calculate Eta-squared over players.
        grand_mean = df_players[metric].mean()
        ss_between = sum(len(group) * (group[metric].mean() - grand_mean) ** 2 for group in groups)
        ss_total = ((df_players[metric] - grand_mean) ** 2).sum()

        # Calculate 95% confidence intervals of game-weighted means clustered by player.
        confidence_intervals = {}

        for cid, group in zip(cluster_ids, groups):
            weighted_mean = np.average(group[metric], weights=group["game_count"])
            residual_sum = ((group["game_count"] * (group[metric] - weighted_mean)) ** 2).sum()
            standard_error = np.sqrt(len(group) / (len(group) - 1) * residual_sum) / group["game_count"].sum()
            confidence_intervals[int(cid)] = float(stats.norm.ppf(0.975) * standard_error)

        summary[metric] = {
            "f_statistic": float(f_statistic),
            "p_value": float(p_value),
            "eta_squared": float(ss_between / ss_total),
            "confidence_intervals": confidence_intervals,
        }

    summary["sample_sizes"] = {int(cid): len(df_players.loc[cid]) for cid in cluster_ids}

    return summary


def run_evaluation() -> None:
    """Execute the statistical evaluation."""
    logging.info("Starting the statistical evaluation...")

    # Load clustering features.
    logging.info("Loading clustering features from %s...", config.CLUSTERING_FEATURES_PATH)
    df_clustering = pd.read_parquet(config.CLUSTERING_FEATURES_PATH)

    # Connect to DuckDB.
    conn = duckdb.connect(str(config.MAHJONG_DB_PATH))

    try:
        # Register the pandas dataframe as a virtual table in DuckDB.
        conn.register("clusters", df_clustering)

        # Evaluate cluster strength.
        logging.info("Evaluating absolute cluster strength...")
        df_strength = query.fetch_cluster_strength(conn)

        config.RESULTS_ANALYSIS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
        df_strength.to_csv(config.CLUSTER_STRENGTH_STATS_PATH, index=False)
        logging.info("Successfully saved cluster strength stats to %s", config.CLUSTER_STRENGTH_STATS_PATH)

        # Evaluate statistical significance.
        significance_summary = evaluate_cluster_strength(conn)

        config.RESULTS_ANALYSIS_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
        config.CLUSTER_STRENGTH_SIGNIFICANCE_SUMMARY_PATH.write_text(json.dumps(significance_summary, indent=2), encoding="utf-8")
        logging.info(
            "Successfully saved cluster strength significance summary to %s",
            config.CLUSTER_STRENGTH_SIGNIFICANCE_SUMMARY_PATH,
        )

        # Evaluate cluster matchups.
        logging.info("Evaluating the matchup between different clusters...")
        df_matchups = query.fetch_cluster_matchups(conn)

        df_matchups.to_csv(config.CLUSTER_MATCHUP_STATS_PATH, index=False)
        logging.info("Successfully saved cluster matchup stats to %s", config.CLUSTER_MATCHUP_STATS_PATH)

    finally:
        # Close connection.
        conn.close()


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Evaluation process execution.
    run_evaluation()
