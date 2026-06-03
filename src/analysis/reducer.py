import argparse
import json
import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import src.config as config
import src.utils as utils


def reduce_dimensions(df_metrics: pd.DataFrame) -> tuple:
    """Reduce the dimensionality of process metrics using PCA."""
    features = df_metrics[config.PROCESS_METRICS_COLS].values

    # Standardize
    logging.info("Standardizing process metrics...")
    scaler = StandardScaler()
    standardized_features = scaler.fit_transform(features)

    # Fit full PCA to extract variance metrics
    logging.info("Fitting full PCA to extract variance metrics...")
    pca_full = PCA(random_state=config.RANDOM_SEED)
    pca_full.fit(standardized_features)

    # Apply geometric constraint
    optimal_component_count = config.OPTIMAL_PCA_COMPONENTS
    logging.info("PCA components fixed to %d.", optimal_component_count)

    # Project data with optimal components
    pca_optimal = PCA(n_components=optimal_component_count, random_state=config.RANDOM_SEED)
    pca_features = pca_optimal.fit_transform(standardized_features)

    # Create output dataframe
    df_pca = df_metrics[["player_name"]].copy()

    for i in range(optimal_component_count):
        df_pca[f"pc_{i+1}"] = pca_features[:, i]

    return df_pca, scaler, pca_full, pca_optimal


def run_reduction() -> None:
    """Execute the dimensionality reduction."""
    logging.info("Starting dimensionality reduction (PCA)...")

    # Load process metrics
    logging.info("Loading process metrics from %s...", config.PROCESS_METRICS_PATH)
    df_metrics = pd.read_parquet(config.PROCESS_METRICS_PATH)

    # Reduce dimensionality
    df_pca, scaler, pca_full, pca_optimal = reduce_dimensions(df_metrics)

    eigenvalues = pca_full.explained_variance_
    cumulative_explained_variance = np.cumsum(pca_full.explained_variance_ratio_)
    optimal_component_count = config.OPTIMAL_PCA_COMPONENTS

    # Save standard scaler, PCA model, and projected features
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    logging.info("Successfully saved standard scaler to %s", config.SCALER_PATH)

    with open(config.PCA_MODEL_PATH, "wb") as f:
        pickle.dump(pca_optimal, f)

    logging.info("Successfully saved PCA model to %s", config.PCA_MODEL_PATH)

    df_pca.to_parquet(config.PCA_FEATURES_PATH, index=False)
    logging.info("Successfully saved PCA features to %s", config.PCA_FEATURES_PATH)

    # Save Summary
    config.RESULTS_ANALYSIS_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "sample_count": len(df_metrics),
        "original_feature_count": len(config.PROCESS_METRICS_COLS),
        "optimal_component_count": optimal_component_count,
        "cumulative_explained_variance": float(np.sum(pca_optimal.explained_variance_ratio_)),
    }
    config.PCA_FEATURES_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved PCA features summary to %s", config.PCA_FEATURES_SUMMARY_PATH)

    # Save Tables
    config.RESULTS_ANALYSIS_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # PCA variance statistics
    df_variance = pd.DataFrame(
        {
            "principal_component": [f"PC{i+1}" for i in range(len(eigenvalues))],
            "eigenvalue": eigenvalues,
            "explained_variance_ratio": pca_full.explained_variance_ratio_,
            "cumulative_explained_variance": cumulative_explained_variance,
        }
    )
    df_variance.to_csv(config.PCA_VARIANCE_STATS_PATH, index=False)
    logging.info("Successfully saved PCA variance stats table to %s", config.PCA_VARIANCE_STATS_PATH)

    # PCA factor loadings
    df_loadings = (
        pd.DataFrame(
            pca_optimal.components_,
            columns=config.PROCESS_METRICS_COLS,
            index=[f"PC{i+1}" for i in range(optimal_component_count)],
        )
        .reset_index()
        .rename(columns={"index": "principal_component"})
    )
    df_loadings.to_csv(config.PCA_FACTOR_LOADINGS_PATH, index=False)
    logging.info("Successfully saved PCA factor loadings table to %s", config.PCA_FACTOR_LOADINGS_PATH)


if __name__ == "__main__":
    # Argument parser configuration
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # Logging configuration initialization
    utils.setup_logging()

    # Reduction process execution
    run_reduction()
