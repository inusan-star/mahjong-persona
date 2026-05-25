import argparse
import json
import logging

import duckdb
import numpy as np
import pandas as pd

import src.config as config
import src.db.queries as queries
import src.utils as utils


def calculate_process_metrics(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Calculate the process metrics for each player."""
    # Volume filtering
    df = df_raw[df_raw["total_rounds"] >= config.MIN_ROUNDS].copy()

    # Calculate process metrics
    # Call Rate
    df["call_rate"] = df["total_calls"] / df["total_rounds"]

    # Riichi Rate
    df["riichi_rate"] = df["total_riichis"] / df["total_rounds"]

    # Win Rate
    df["win_rate"] = df["total_wins"] / df["total_rounds"]

    # Deal-in Rate
    df["deal_in_rate"] = df["total_deal_ins"] / df["total_rounds"]

    # Avg Win Score
    df["avg_win_score"] = np.where(df["total_wins"] > 0, df["total_win_score"] / df["total_wins"], 0.0)

    # Avg Deal-in Score
    df["avg_deal_in_score"] = np.where(df["total_deal_ins"] > 0, df["total_deal_in_score"] / df["total_deal_ins"], 0.0)

    # Extract final metrics columns
    metrics_cols = [
        "player_name",
        "call_rate",
        "riichi_rate",
        "win_rate",
        "deal_in_rate",
        "avg_win_score",
        "avg_deal_in_score",
    ]

    return df[metrics_cols].reset_index(drop=True)


def run_calculation() -> None:
    """Execute the calculation."""
    logging.info("Starting process metrics calculation...")

    # Connect to DuckDB
    conn = duckdb.connect(str(config.MAHJONG_DB_PATH))

    try:
        # Fetch raw stats
        logging.info("Fetching raw statistics from DuckDB...")
        df_raw = queries.fetch_player_raw_stats(conn, is_ai=False)
        logging.info("Fetched data for %d players.", len(df_raw))

        # Calculate process metrics
        logging.info("Calculating process metrics (MIN_ROUNDS=%d)...", config.MIN_ROUNDS)
        df_metrics = calculate_process_metrics(df_raw)
        logging.info("Calculated process metrics for %d valid players.", len(df_metrics))

        # Save process metrics
        config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        df_metrics.to_parquet(config.PROCESS_METRICS_PATH, index=False)
        logging.info("Successfully saved process metrics to %s", config.PROCESS_METRICS_PATH)

        # Save process metrics summary
        config.RESULTS_ANALYSIS_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
        summary = {
            "min_rounds": config.MIN_ROUNDS,
            "total_players": len(df_raw),
            "valid_players": len(df_metrics),
        }
        config.PROCESS_METRICS_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logging.info("Successfully saved process metrics summary to %s", config.PROCESS_METRICS_SUMMARY_PATH)

    finally:
        conn.close()


if __name__ == "__main__":
    # Argument parser configuration
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # Logging configuration initialization
    utils.setup_logging()

    # Calculation process execution
    run_calculation()
