import json
import logging
import pickle

import pandas as pd

import src.config as config
import src.utils as utils


def run_player_mapping() -> None:
    """Map external player stats."""
    logging.info("Starting external player stats mapping...")

    # Load player stats.
    logging.info("Loading external player stats from %s...", config.PLAYER_STATS_PATH)
    df_player_stats = pd.read_csv(config.PLAYER_STATS_PATH)

    required_cols = ["period", "player_name"] + config.PROCESS_METRICS_COLS
    missing_cols = [col for col in required_cols if col not in df_player_stats.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns in {config.PLAYER_STATS_PATH}: {missing_cols}")

    # Load Tenhou-trained models.
    logging.info("Loading standard scaler from %s...", config.SCALER_PATH)

    with open(config.SCALER_PATH, "rb") as model_file:
        scaler = pickle.load(model_file)

    logging.info("Loading PCA model from %s...", config.PCA_MODEL_PATH)

    with open(config.PCA_MODEL_PATH, "rb") as model_file:
        pca = pickle.load(model_file)

    logging.info("Loading GMM model from %s...", config.GMM_MODEL_PATH)

    with open(config.GMM_MODEL_PATH, "rb") as model_file:
        gmm = pickle.load(model_file)

    # Apply Tenhou-trained mapping.
    features = df_player_stats[config.PROCESS_METRICS_COLS].values
    standardized_features = scaler.transform(features)
    pca_features = pca.transform(standardized_features)
    cluster_ids = gmm.predict(pca_features)
    responsibilities = gmm.predict_proba(pca_features)

    df_assignment = df_player_stats[required_cols].copy()

    for cluster_index in range(pca_features.shape[1]):
        df_assignment[f"pc_{cluster_index + 1}"] = pca_features[:, cluster_index]

    df_assignment["cluster_id"] = cluster_ids

    for cluster_index in range(responsibilities.shape[1]):
        df_assignment[f"prob_cluster_{cluster_index}"] = responsibilities[:, cluster_index]

    # Build period-level cluster distribution table.
    df_raw_distribution = df_assignment.groupby(["period", "cluster_id"]).size().rename("player_count")

    all_periods = df_assignment["period"].unique()
    all_clusters = list(range(responsibilities.shape[1]))
    full_index = pd.MultiIndex.from_product([all_periods, all_clusters], names=["period", "cluster_id"])

    df_distribution = df_raw_distribution.reindex(full_index, fill_value=0).reset_index().sort_values(["period", "cluster_id"]).reset_index(drop=True)

    df_distribution["period_total_players"] = df_distribution.groupby("period")["player_count"].transform("sum")
    df_distribution["cluster_ratio"] = df_distribution.apply(
        lambda row: row["player_count"] / row["period_total_players"] if row["period_total_players"] > 0 else 0.0, axis=1
    )

    # Build player-level cluster stability table.
    stability_rows = []

    for player_name, group in df_assignment.sort_values(["player_name", "period"]).groupby("player_name"):
        period_count = int(group["period"].nunique())
        cluster_counts = group["cluster_id"].value_counts().sort_values(ascending=False)
        mode_cluster_count = int(cluster_counts.iloc[0])

        tied_clusters = [int(cluster_id) for cluster_id, count in cluster_counts.items() if count == mode_cluster_count]

        if len(tied_clusters) > 1:
            logging.warning(
                "Tie-break triggered for player '%s': multiple clusters %s have the same mode count of %d.",
                player_name,
                tied_clusters,
                mode_cluster_count,
            )
            best_cluster_id = tied_clusters[0]
            max_total_probability = -1.0

            for target_cluster_id in tied_clusters:
                current_total_probability = float(group[f"prob_cluster_{target_cluster_id}"].sum())

                if current_total_probability > max_total_probability:
                    max_total_probability = current_total_probability
                    best_cluster_id = target_cluster_id

            mode_cluster_id = best_cluster_id

        else:
            mode_cluster_id = int(cluster_counts.index[0])

        unique_cluster_count = int(group["cluster_id"].nunique())
        cluster_sequence = ";".join([f"{period}:{int(cluster_id)}" for period, cluster_id in zip(group["period"], group["cluster_id"])])

        stability_rows.append(
            {
                "player_name": player_name,
                "period_count": period_count,
                "mode_cluster_id": mode_cluster_id,
                "mode_cluster_count": mode_cluster_count,
                "mode_cluster_ratio": mode_cluster_count / period_count if period_count > 0 else 0.0,
                "unique_cluster_count": unique_cluster_count,
                "is_stable": unique_cluster_count == 1,
                "cluster_sequence": cluster_sequence,
            }
        )

    df_stability = (
        pd.DataFrame(stability_rows)
        .sort_values(["period_count", "mode_cluster_ratio", "player_name"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    multi_period_mask = df_stability["period_count"] >= 2
    df_multi_period = df_stability[multi_period_mask]

    # Save summary.
    config.RESULTS_ANALYSIS_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

    periods_with_multi_clusters = int((df_distribution[df_distribution["player_count"] > 0].groupby("period")["cluster_id"].nunique() >= 2).sum())
    multi_period_player_count = int(df_multi_period.shape[0])
    stable_player_count = int(df_multi_period["is_stable"].sum()) if multi_period_player_count > 0 else 0

    summary = {
        "sample_count": int(df_assignment.shape[0]),
        "period_count": int(df_assignment["period"].nunique()),
        "periods_with_multi_clusters": periods_with_multi_clusters,
        "unique_player_count": int(df_assignment["player_name"].nunique()),
        "multi_period_player_count": multi_period_player_count,
        "stable_player_count": stable_player_count,
        "stable_player_ratio": (float(stable_player_count / multi_period_player_count) if multi_period_player_count > 0 else 0.0),
        "mean_mode_cluster_ratio": (float(df_multi_period["mode_cluster_ratio"].mean()) if multi_period_player_count > 0 else 0.0),
    }

    config.EXTERNAL_PLAYER_MAPPING_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved external player mapping summary to %s", config.EXTERNAL_PLAYER_MAPPING_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_ANALYSIS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df_assignment.to_csv(config.EXTERNAL_PLAYER_CLUSTER_ASSIGNMENTS_PATH, index=False)
    logging.info("Successfully saved external player cluster assignments to %s", config.EXTERNAL_PLAYER_CLUSTER_ASSIGNMENTS_PATH)

    df_distribution.to_csv(config.EXTERNAL_PLAYER_PERIOD_CLUSTER_DISTRIBUTION_PATH, index=False)
    logging.info(
        "Successfully saved external player period cluster distribution to %s",
        config.EXTERNAL_PLAYER_PERIOD_CLUSTER_DISTRIBUTION_PATH,
    )

    df_stability.to_csv(config.EXTERNAL_PLAYER_CLUSTER_STABILITY_PATH, index=False)
    logging.info(
        "Successfully saved external player cluster stability to %s",
        config.EXTERNAL_PLAYER_CLUSTER_STABILITY_PATH,
    )


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Mapping process execution.
    run_player_mapping()
