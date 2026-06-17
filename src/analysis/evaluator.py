import argparse
import json
import logging

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

import src.config as config
import src.db.queries as queries
import src.utils as utils


def evaluate_cluster_strength(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Evaluate the absolute strength of each cluster."""
    logging.info("Evaluating absolute cluster strength...")

    # Fetch cluster strength
    df_strength = queries.fetch_cluster_strength(conn)

    return df_strength


def evaluate_cluster_strength_significance(conn: duckdb.DuckDBPyConnection) -> dict:
    """Evaluate statistical significance for cluster strength."""
    logging.info("Evaluating statistical significance for cluster strength...")

    # Fetch raw ranks and scores
    df_ranks = queries.fetch_cluster_ranks_scores(conn)

    # Group metrics by cluster
    cluster_ids = sorted(df_ranks["cluster_id"].unique())
    rank_groups = [df_ranks[df_ranks["cluster_id"] == cid]["rank"].values for cid in cluster_ids]
    score_groups = [df_ranks[df_ranks["cluster_id"] == cid]["final_score"].values for cid in cluster_ids]
    sample_sizes = {int(cid): len(group) for cid, group in zip(cluster_ids, rank_groups)}

    # Perform One-Way ANOVA
    f_statistic_rank, p_value_rank = stats.f_oneway(*rank_groups)
    f_statistic_score, p_value_score = stats.f_oneway(*score_groups)

    # Calculate Eta-squared and Standard Deviations for rank
    all_ranks = df_ranks["rank"].values
    grand_mean_rank = np.mean(all_ranks)
    ss_total_rank = np.sum((all_ranks - grand_mean_rank) ** 2)

    ss_between_rank = 0.0
    rank_stds = {}

    for cid, group in zip(cluster_ids, rank_groups):
        group_mean = np.mean(group)
        ss_between_rank += len(group) * ((group_mean - grand_mean_rank) ** 2)
        rank_stds[int(cid)] = float(np.std(group, ddof=1)) if len(group) > 1 else 0.0

    eta_squared_rank = float(ss_between_rank / ss_total_rank) if ss_total_rank > 0 else 0.0

    # Calculate Eta-squared and Standard Deviations for final score
    all_scores = df_ranks["final_score"].values
    grand_mean_score = np.mean(all_scores)
    ss_total_score = np.sum((all_scores - grand_mean_score) ** 2)

    ss_between_score = 0.0
    score_stds = {}

    for cid, group in zip(cluster_ids, score_groups):
        group_mean = np.mean(group)
        ss_between_score += len(group) * ((group_mean - grand_mean_score) ** 2)
        score_stds[int(cid)] = float(np.std(group, ddof=1)) if len(group) > 1 else 0.0

    eta_squared_score = float(ss_between_score / ss_total_score) if ss_total_score > 0 else 0.0

    summary = {
        "rank": {
            "f_statistic": float(f_statistic_rank),
            "p_value": float(p_value_rank),
            "eta_squared": eta_squared_rank,
            "standard_deviations": rank_stds,
        },
        "final_score": {
            "f_statistic": float(f_statistic_score),
            "p_value": float(p_value_score),
            "eta_squared": eta_squared_score,
            "standard_deviations": score_stds,
        },
        "sample_sizes": sample_sizes,
    }

    return summary


def evaluate_cluster_matchups(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Evaluate the matchup between different clusters."""
    logging.info("Evaluating the matchup between different clusters...")

    # Fetch cluster matchups
    df_matchups = queries.fetch_cluster_matchups(conn)

    return df_matchups


def run_evaluation() -> None:
    """Execute the statistical evaluation."""
    logging.info("Starting the statistical evaluation...")

    # Load clustering features
    logging.info("Loading clustering features from %s...", config.CLUSTERING_FEATURES_PATH)
    df_clustering = pd.read_parquet(config.CLUSTERING_FEATURES_PATH)

    # Connect to DuckDB
    conn = duckdb.connect(str(config.MAHJONG_DB_PATH))

    try:
        # Register the pandas dataframe as a virtual table in DuckDB
        conn.register("clusters", df_clustering)

        # Evaluate cluster strength
        df_strength = evaluate_cluster_strength(conn)

        config.RESULTS_ANALYSIS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
        df_strength.to_csv(config.CLUSTER_STRENGTH_STATS_PATH, index=False)
        logging.info("Successfully saved cluster strength stats to %s", config.CLUSTER_STRENGTH_STATS_PATH)

        # Evaluate statistical significance
        significance_summary = evaluate_cluster_strength_significance(conn)

        config.RESULTS_ANALYSIS_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
        config.CLUSTER_STRENGTH_SIGNIFICANCE_SUMMARY_PATH.write_text(json.dumps(significance_summary, indent=2), encoding="utf-8")
        logging.info(
            "Successfully saved cluster strength significance summary to %s",
            config.CLUSTER_STRENGTH_SIGNIFICANCE_SUMMARY_PATH,
        )

        # Evaluate cluster matchups
        df_matchups = evaluate_cluster_matchups(conn)

        df_matchups.to_csv(config.CLUSTER_MATCHUP_STATS_PATH, index=False)
        logging.info("Successfully saved cluster matchup stats to %s", config.CLUSTER_MATCHUP_STATS_PATH)

    finally:
        # Close connection
        conn.close()


if __name__ == "__main__":
    # Argument parser configuration
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # Logging configuration initialization
    utils.setup_logging()

    # Evaluation process execution
    run_evaluation()