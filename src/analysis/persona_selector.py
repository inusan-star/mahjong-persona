import json
import itertools
import logging

import numpy as np
import pandas as pd

import src.config as config
import src.utils as utils


def run_persona_selection() -> None:
    """Select target personas."""
    logging.info("Starting target personas selection...")

    # Load clustering features.
    logging.info("Loading clustering features from %s...", config.CLUSTERING_FEATURES_PATH)
    df_features = pd.read_parquet(config.CLUSTERING_FEATURES_PATH)

    # Extract probability columns.
    prob_cols = sorted([col for col in df_features.columns if col.startswith("prob_cluster_")])
    num_clusters = len(prob_cols)
    logging.info("Detected %d clusters.", num_clusters)

    responsibilities = df_features[prob_cols].values
    selected_indices = set()
    rows_list = []

    # Pure Archetypes Selection.
    pure_count = 0

    for cluster_index in range(num_clusters):
        available_df = df_features[~df_features.index.isin(selected_indices)]
        top_pure_indices = available_df[f"prob_cluster_{cluster_index}"].nlargest(config.NUM_PURE_PER_CLUSTER).index

        for idx in top_pure_indices:
            selected_indices.add(idx)
            row_data = df_features.loc[idx].copy()
            row_data["selection_category"] = f"pure_{cluster_index}"
            rows_list.append(row_data)
            pure_count += 1

    logging.info("Selected %d pure archetype players.", pure_count)

    # Hybrid Archetypes Selection.
    pairs_list = list(itertools.combinations(range(num_clusters), 2))
    hybrid_count = 0

    for cluster_a, cluster_b in pairs_list:
        gamma_a = responsibilities[:, cluster_a]
        gamma_b = responsibilities[:, cluster_b]
        other_gamma_sum = 1.0 - (gamma_a + gamma_b)

        # Simplex loss: |gamma_a - 0.5| + |gamma_b - 0.5| + (1 - gamma_a - gamma_b)
        hybrid_loss = np.abs(gamma_a - 0.5) + np.abs(gamma_b - 0.5) + other_gamma_sum

        available_mask = ~df_features.index.isin(selected_indices)
        masked_hybrid_loss = np.where(available_mask, hybrid_loss, np.inf)

        top_hybrid_indices = np.argsort(masked_hybrid_loss)[: config.NUM_HYBRID_PER_PAIR]

        for idx in top_hybrid_indices:
            if masked_hybrid_loss[idx] == np.inf:
                continue

            selected_indices.add(idx)
            row_data = df_features.loc[idx].copy()
            row_data["selection_category"] = f"hybrid_{cluster_a}_{cluster_b}"
            rows_list.append(row_data)
            hybrid_count += 1

    logging.info("Selected %d hybrid archetype players.", hybrid_count)

    # Random Archetypes Selection.
    remaining_df = df_features[~df_features.index.isin(selected_indices)]
    random_indices = remaining_df.sample(
        n=config.NUM_RANDOM,
        random_state=config.RANDOM_SEED,
    ).index

    random_count = 0

    for idx in random_indices:
        selected_indices.add(idx)
        row_data = df_features.loc[idx].copy()
        row_data["selection_category"] = "random"
        rows_list.append(row_data)
        random_count += 1

    logging.info("Selected %d random archetype players.", random_count)

    # Create DataFrame for selected target personas.
    df_targets = pd.DataFrame(rows_list).reset_index(drop=True)

    # Save Summary JSON.
    config.RESULTS_ANALYSIS_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "cluster_count": num_clusters,
        "num_pure_per_cluster": config.NUM_PURE_PER_CLUSTER,
        "num_hybrid_per_pair": config.NUM_HYBRID_PER_PAIR,
        "num_random_target_personas": config.NUM_RANDOM,
        "total_selected_players": len(df_targets),
        "pure_archetypes_count": pure_count,
        "hybrid_archetypes_count": hybrid_count,
        "random_archetypes_count": random_count,
    }
    config.TARGET_PERSONAS_SUMMARY_PATH.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    logging.info("Successfully saved target personas summary to %s", config.TARGET_PERSONAS_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_ANALYSIS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df_targets.to_csv(config.TARGET_PERSONAS_PATH, index=False)
    logging.info("Successfully saved target personas to %s", config.TARGET_PERSONAS_PATH)


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Target personas selection execution.
    run_persona_selection()
