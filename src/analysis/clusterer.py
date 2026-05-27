import argparse
import json
import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

import src.config as config
import src.utils as utils


def evaluate_gmm_components(features: np.ndarray) -> tuple:
    """Evaluate GMM components using BIC and AIC to determine the optimal component count."""
    logging.info("Evaluating GMM components from %d to %d...", config.MIN_GMM_COMPONENTS, config.MAX_GMM_COMPONENTS)

    evaluation_rows = []
    best_bic = np.inf
    best_aic = np.inf
    optimal_bic_component_count = config.MIN_GMM_COMPONENTS
    optimal_aic_component_count = config.MIN_GMM_COMPONENTS

    for component_count in range(config.MIN_GMM_COMPONENTS, config.MAX_GMM_COMPONENTS + 1):
        gmm = GaussianMixture(n_components=component_count, random_state=config.RANDOM_SEED)
        gmm.fit(features)

        bic = gmm.bic(features)
        aic = gmm.aic(features)

        evaluation_rows.append(
            {
                "component_count": component_count,
                "bic": bic,
                "aic": aic,
            }
        )

        # Update optimal component count based on BIC and AIC
        if bic < best_bic:
            best_bic = bic
            optimal_bic_component_count = component_count

        if aic < best_aic:
            best_aic = aic
            optimal_aic_component_count = component_count

    df_eval = pd.DataFrame(evaluation_rows)

    return df_eval, best_bic, best_aic, optimal_bic_component_count, optimal_aic_component_count


def run_clustering() -> None:
    """Execute the probabilistic style clustering."""
    logging.info("Starting the probabilistic style clustering (GMM)...")

    # Load PCA features and original process metrics
    logging.info("Loading PCA features from %s...", config.PCA_FEATURES_PATH)
    df_pca = pd.read_parquet(config.PCA_FEATURES_PATH)

    logging.info("Loading original process metrics from %s...", config.PROCESS_METRICS_PATH)
    df_metrics = pd.read_parquet(config.PROCESS_METRICS_PATH)

    # Extract PCA features
    pc_cols = [f"pc_{i+1}" for i in range(config.OPTIMAL_PCA_COMPONENTS)]
    pca_features = df_pca[pc_cols].values

    # Evaluate GMM components to determine the optimal component count
    df_eval, best_bic, best_aic, optimal_bic_component_count, optimal_aic_component_count = evaluate_gmm_components(
        pca_features
    )
    optimal_component_count = optimal_bic_component_count
    logging.info("Optimal GMM components determined by minimum BIC: %d.", optimal_component_count)

    # Fit final GMM with the optimal component count
    logging.info("Fitting final GMM with %d components...", optimal_component_count)
    gmm_optimal = GaussianMixture(n_components=optimal_component_count, random_state=config.RANDOM_SEED)
    gmm_optimal.fit(pca_features)

    # Predict clusters (Hard assignments) and probabilities (Soft assignments)
    cluster_labels = gmm_optimal.predict(pca_features)
    responsibilities = gmm_optimal.predict_proba(pca_features)

    df_clustering = df_pca.copy()
    df_clustering["cluster_id"] = cluster_labels

    for i in range(optimal_component_count):
        df_clustering[f"prob_cluster_{i}"] = responsibilities[:, i]

    # Save GMM model and clustering features
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(config.GMM_MODEL_PATH, "wb") as f:
        pickle.dump(gmm_optimal, f)

    logging.info("Successfully saved GMM model to %s", config.GMM_MODEL_PATH)

    df_clustering.to_parquet(config.CLUSTERING_FEATURES_PATH, index=False)
    logging.info("Successfully saved clustering features to %s", config.CLUSTERING_FEATURES_PATH)

    # Save Summary
    config.RESULTS_ANALYSIS_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "sample_count": len(df_clustering),
        "selected_component_count": optimal_component_count,
        "bic": best_bic,
        "bic_optimal_component_count": optimal_bic_component_count,
        "aic": best_aic,
        "aic_optimal_component_count": optimal_aic_component_count,
    }
    config.CLUSTERING_FEATURES_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved clustering features summary to %s", config.CLUSTERING_FEATURES_SUMMARY_PATH)

    # Save Tables
    config.RESULTS_ANALYSIS_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # GMM evaluation statistics (BIC/AIC curve)
    df_eval.to_csv(config.GMM_EVALUATION_STATS_PATH, index=False)
    logging.info("Successfully saved GMM evaluation stats table to %s", config.GMM_EVALUATION_STATS_PATH)

    # GMM cluster centers in PCA space
    df_centers = (
        pd.DataFrame(
            gmm_optimal.means_,
            columns=pc_cols,
            index=[f"Cluster_{i}" for i in range(optimal_component_count)],
        )
        .reset_index()
        .rename(columns={"index": "cluster_id"})
    )
    df_centers["mixing_coefficient"] = gmm_optimal.weights_
    df_centers.to_csv(config.GMM_CLUSTER_CENTERS_PATH, index=False)
    logging.info("Successfully saved GMM cluster centers table to %s", config.GMM_CLUSTER_CENTERS_PATH)

    # Calculate soft-assignment weighted metrics
    weighted_metrics_rows = []
    for i in range(optimal_component_count):
        weights = responsibilities[:, i]
        total_weight = np.sum(weights)

        # Calculate weighted mean for each original process metric
        cluster_row = {
            "cluster_id": f"Cluster_{i}",
            "expected_player_count": float(total_weight),
        }

        for col in config.PROCESS_METRICS_COLS:
            raw_values = df_metrics[col].values
            weighted_mean = np.sum(raw_values * weights) / total_weight
            cluster_row[col] = weighted_mean

        weighted_metrics_rows.append(cluster_row)

    df_cluster_original_metrics = pd.DataFrame(weighted_metrics_rows)
    df_cluster_original_metrics.to_csv(config.GMM_CLUSTER_ORIGINAL_METRICS_PATH, index=False)
    logging.info(
        "Successfully saved GMM cluster original metrics table to %s", config.GMM_CLUSTER_ORIGINAL_METRICS_PATH
    )


if __name__ == "__main__":
    # Argument parser configuration
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # Logging configuration initialization
    utils.setup_logging()

    # Clustering process execution
    run_clustering()
