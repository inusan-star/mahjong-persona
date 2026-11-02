import json
import logging
from pathlib import Path
import pickle
from typing import Iterator

import duckdb
import numpy as np
import pandas as pd

from src.analysis.metrics_calculator import calculate_process_metrics
import src.config as config
import src.db.db_query as query
from src.evaluation.statistics_utils import adjust_holm, bootstrap_ci, spearman_test, split_half_reliability, split_half_statistics, wilcoxon_test
import src.utils as utils


def _project_styles(df_metrics: pd.DataFrame) -> pd.DataFrame:
    """Project process metrics into the style space."""
    with open(config.SCALER_PATH, "rb") as model_file:
        scaler = pickle.load(model_file)

    with open(config.PCA_MODEL_PATH, "rb") as model_file:
        pca = pickle.load(model_file)

    with open(config.GMM_MODEL_PATH, "rb") as model_file:
        gmm = pickle.load(model_file)

    pca_features = pca.transform(scaler.transform(df_metrics[config.PROCESS_METRICS_COLS].to_numpy()))

    return df_metrics.assign(pc_1=pca_features[:, 0], pc_2=pca_features[:, 1], cluster_id=gmm.predict(pca_features))


def _load_human_metrics(persona_ids: list[str], player_names: list[str]) -> pd.DataFrame:
    """Load the actual metrics of the personas and the base population."""
    df_targets = pd.read_csv(config.TARGET_PERSONAS_PATH).set_index("player_name")
    df_personas = pd.read_parquet(config.PROCESS_METRICS_PATH).set_index("player_name").loc[player_names].reset_index()
    df_personas.insert(0, "persona_id", persona_ids)
    df_personas.insert(2, "selection_category", df_targets.loc[player_names, "selection_category"].to_numpy())

    # Sum the statistics of all seats in the base population games.
    conn = duckdb.connect(str(config.MAHJONG_DB_PATH), read_only=True)

    try:
        conn.register("population_games", pd.read_parquet(config.BASE_SPLIT_GAMES_PATH, columns=["game_id"]))
        df_raw = query.fetch_population_raw_stats(conn)

    finally:
        conn.close()

    df_population = calculate_process_metrics(df_raw.assign(player_name="population"))
    df_population.insert(0, "persona_id", "population")

    return _project_styles(pd.concat([df_personas, df_population], ignore_index=True))


def _load_agent_metrics(persona_ids: list[str]) -> pd.DataFrame:
    """Load the metrics of the agents in each match and method."""
    conn = duckdb.connect(str(config.MATCHES_DB_PATH), read_only=True)

    try:
        df_raw = query.fetch_player_raw_stats(conn, is_ai=True)

    finally:
        conn.close()

    df_metrics = calculate_process_metrics(df_raw).set_index("player_name")
    frames = []

    # Select the persona agents and the base agent of each condition.
    for match in config.MATCH_TARGETS_MAPPING:
        for method in config.FINETUNE_METHODS_MAPPING:
            match_name = match if match == "base_opponent" else f"{match}_{method}"
            prefix = f"{method}/" if match == "base_opponent" else ""
            player_names = [f"{match_name}:{prefix}{persona_id}" for persona_id in persona_ids] + [f"{match_name}:base"]
            df_condition = df_metrics.loc[player_names].reset_index()
            df_condition.insert(0, "match", match)
            df_condition.insert(1, "method", method)
            df_condition.insert(2, "persona_id", persona_ids + ["base"])
            frames.append(df_condition)

    return _project_styles(pd.concat(frames, ignore_index=True))


def _iterate_conditions(df: pd.DataFrame) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """Iterate the rows of each match and method."""
    for match in config.MATCH_TARGETS_MAPPING:
        for method in config.FINETUNE_METHODS_MAPPING:
            yield match, method, df.loc[(df["match"] == match) & (df["method"] == method)]


def _calculate_metric_stats(df_personas: pd.DataFrame, df_agents: pd.DataFrame) -> pd.DataFrame:
    """Calculate the rank correlation and spread ratio of each metric."""
    rows = []

    for match, method, df_condition in _iterate_conditions(df_agents):
        df_condition = df_condition.set_index("persona_id").loc[df_personas.index]

        for metric in config.PROCESS_METRICS_COLS + ["pc_1", "pc_2"]:
            human_values = df_personas[metric].to_numpy(dtype=float)
            agent_values = df_condition[metric].to_numpy(dtype=float)
            correlation = spearman_test(human_values, agent_values)

            # Calculate 95% confidence intervals of the spread ratio by resampling personas.
            ci_lower, ci_upper = bootstrap_ci(
                lambda indices: agent_values[indices].std(axis=1, ddof=1) / human_values[indices].std(axis=1, ddof=1), len(human_values)
            )

            rows.append(
                {
                    "match": match,
                    "method": method,
                    "metric": metric,
                    "spearman_correlation": correlation["correlation"],
                    "p_value": correlation["p_value"],
                    "spread_ratio": float(agent_values.std(ddof=1) / human_values.std(ddof=1)),
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                }
            )

    df = pd.DataFrame(rows)
    df.insert(5, "holm_p_value", np.array(adjust_holm(df["p_value"].tolist())))

    return df


def _calculate_style_distance(df_personas: pd.DataFrame, df_agents: pd.DataFrame, population_position: np.ndarray) -> pd.DataFrame:
    """Calculate the style space distance from each persona to the base population and agents."""
    human_positions = df_personas[["pc_1", "pc_2"]].to_numpy(dtype=float)
    frames = []

    for match, method, df_condition in _iterate_conditions(df_agents):
        df_condition = df_condition.set_index("persona_id")
        agent_positions = df_condition.loc[df_personas.index, ["pc_1", "pc_2"]].to_numpy(dtype=float)
        base_position = df_condition.loc["base", ["pc_1", "pc_2"]].to_numpy(dtype=float)

        frames.append(
            pd.DataFrame(
                {
                    "match": match,
                    "method": method,
                    "persona_id": df_personas.index,
                    "population_distance": np.linalg.norm(human_positions - population_position, axis=1),
                    "base_distance": np.linalg.norm(human_positions - base_position, axis=1),
                    "agent_distance": np.linalg.norm(human_positions - agent_positions, axis=1),
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def _calculate_half_styles(sums: np.ndarray) -> np.ndarray:
    """Calculate the process metrics and style positions from summed raw statistics without the volume filtering."""
    rounds, calls, riichis, wins, win_score, deal_ins, deal_in_score = sums.T
    metrics = np.column_stack([calls / rounds, riichis / rounds, wins / rounds, deal_ins / rounds, win_score / wins, deal_in_score / deal_ins])
    df_styles = _project_styles(pd.DataFrame(metrics, columns=pd.Index(config.PROCESS_METRICS_COLS)))

    return df_styles[config.PROCESS_METRICS_COLS + ["pc_1", "pc_2"]].to_numpy()


def _split_half_styles(db_path: Path, player_names: list[str]) -> np.ndarray:
    """Calculate the process metrics and style positions of each player on random halves of the games."""
    conn = duckdb.connect(str(db_path), read_only=True)

    try:
        conn.register("targets", pd.DataFrame({"player_name": player_names}))
        df_raw = query.fetch_target_game_raw_stats(conn)

    finally:
        conn.close()

    group_codes = pd.Index(player_names).get_indexer(pd.Index(df_raw["player_name"]))

    return split_half_statistics(group_codes, df_raw.drop(columns=["player_name", "game_id"]).to_numpy(), _calculate_half_styles)


def _calculate_reliability(human_halves: np.ndarray, agent_halves: np.ndarray, df_persona_agents: pd.DataFrame) -> pd.DataFrame:
    """Calculate the split-half reliability and noise ceiling of each metric."""
    human_reliabilities = split_half_reliability(human_halves)
    metrics = config.PROCESS_METRICS_COLS + ["pc_1", "pc_2"]
    rows = []

    for match, method, df_condition in _iterate_conditions(df_persona_agents):
        agent_reliabilities = split_half_reliability(agent_halves[:, :, df_condition.index])

        for metric, human_reliability, agent_reliability in zip(metrics, human_reliabilities, agent_reliabilities):
            rows.append(
                {
                    "match": match,
                    "method": method,
                    "metric": metric,
                    "human_reliability": float(human_reliability),
                    "agent_reliability": float(agent_reliability),
                    "noise_ceiling": float(np.sqrt(human_reliability * agent_reliability)),
                }
            )

    return pd.DataFrame(rows)


def _calculate_noise_floor(
    persona_ids: list[str], human_halves: np.ndarray, agent_halves: np.ndarray, df_persona_agents: pd.DataFrame
) -> dict[str, float]:
    """Calculate the expected style space distance between each persona and an agent reproducing it perfectly."""
    # Halve the differences between halves to estimate the errors of the style positions over all games.
    human_errors = (human_halves[:, 0, :, -2:] - human_halves[:, 1, :, -2:]) / 2
    noise_floors = {}

    for match, method, df_condition in _iterate_conditions(df_persona_agents):
        positions = pd.Series(df_condition.index, index=df_condition["persona_id"]).loc[persona_ids].to_numpy()
        agent_errors = (agent_halves[:, 0, positions, -2:] - agent_halves[:, 1, positions, -2:]) / 2
        noise_floors[f"{match}_{method}"] = float(np.linalg.norm(human_errors + agent_errors, axis=-1).mean())

    return noise_floors


def _calculate_environment_shift(df_personas: pd.DataFrame, df_agents: pd.DataFrame) -> pd.DataFrame:
    """Compare each metric of the same agents between the matches."""
    with open(config.SCALER_PATH, "rb") as model_file:
        scaler = pickle.load(model_file)

    with open(config.PCA_MODEL_PATH, "rb") as model_file:
        pca = pickle.load(model_file)

    metrics = config.PROCESS_METRICS_COLS + ["pc_1", "pc_2"]
    process_count = len(config.PROCESS_METRICS_COLS)
    values = {
        (match, method): df_condition.set_index("persona_id").loc[df_personas.index, metrics].to_numpy(dtype=float)
        for match, method, df_condition in _iterate_conditions(df_agents)
    }
    rows = []

    for method in config.FINETUNE_METHODS_MAPPING:
        differences = values["base_opponent", method] - values["league", method]
        mean_differences = differences.mean(axis=0)

        # Split the PC differences into the standardized metric differences weighted by the loadings.
        contributions = np.hstack([pca.components_ * mean_differences[:process_count] / scaler.scale_, np.full((2, 2), np.nan)])

        for index, metric in enumerate(metrics):
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "base_opponent_mean": float(values["base_opponent", method][:, index].mean()),
                    "league_mean": float(values["league", method][:, index].mean()),
                    "mean_difference": float(mean_differences[index]),
                    "pc_1_contribution": float(contributions[0, index]),
                    "pc_2_contribution": float(contributions[1, index]),
                    **wilcoxon_test(differences[:, index]),
                }
            )

    df = pd.DataFrame(rows)
    df["holm_p_value"] = adjust_holm(df["p_value"].tolist())

    return df


def _compare_offset_distance(df_personas: pd.DataFrame, df_agents: pd.DataFrame) -> tuple[dict[str, float], dict[str, dict]]:
    """Compare the style space distance of the same agents between the matches with and without the common offset."""
    human_positions = df_personas[["pc_1", "pc_2"]].to_numpy(dtype=float)
    common_offsets = {}
    distances = {}

    for match, method, df_condition in _iterate_conditions(df_agents):
        agent_positions = df_condition.set_index("persona_id").loc[df_personas.index, ["pc_1", "pc_2"]].to_numpy(dtype=float)
        offset = agent_positions.mean(axis=0) - human_positions.mean(axis=0)
        common_offsets[f"{match}_{method}"] = float(np.linalg.norm(offset))
        distances[match, method, "agent_distance"] = np.linalg.norm(agent_positions - human_positions, axis=1)
        distances[match, method, "offset_removed_agent_distance"] = np.linalg.norm(agent_positions - offset - human_positions, axis=1)

    comparisons = {
        f"{method}_{distance}": {
            "base_opponent_mean": float(distances["base_opponent", method, distance].mean()),
            "league_mean": float(distances["league", method, distance].mean()),
            **wilcoxon_test(distances["base_opponent", method, distance] - distances["league", method, distance]),
        }
        for method in config.FINETUNE_METHODS_MAPPING
        for distance in ["agent_distance", "offset_removed_agent_distance"]
    }

    for comparison, holm_p_value in zip(comparisons.values(), adjust_holm([comparison["p_value"] for comparison in comparisons.values()])):
        comparison["holm_p_value"] = holm_p_value

    return common_offsets, comparisons


def _calculate_cluster_agreement(df_personas: pd.DataFrame, df_agents: pd.DataFrame) -> pd.DataFrame:
    """Calculate the cluster agreement of each selection group."""
    human_clusters = df_personas["cluster_id"].to_numpy()
    groups = df_personas["selection_category"].str.split("_").str[0].to_numpy()
    rows = []

    for match, method, df_condition in _iterate_conditions(df_agents):
        df_condition = df_condition.set_index("persona_id")
        is_agreed = df_condition.loc[df_personas.index, "cluster_id"].to_numpy() == human_clusters
        is_base_agreed = human_clusters == df_condition.loc["base", "cluster_id"]

        for group in ["all", "pure", "hybrid", "random"]:
            mask = np.ones(len(groups), dtype=bool) if group == "all" else groups == group
            group_agreed = is_agreed[mask]

            # Calculate 95% confidence intervals by resampling personas.
            ci_lower, ci_upper = bootstrap_ci(lambda indices: group_agreed[indices].mean(axis=1), len(group_agreed))

            rows.append(
                {
                    "match": match,
                    "method": method,
                    "selection_group": group,
                    "persona_count": int(mask.sum()),
                    "agreement": float(group_agreed.mean()),
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "base_agreement": float(is_base_agreed[mask].mean()),
                }
            )

    return pd.DataFrame(rows)


def _calculate_opponent_composition(player_names: list[str]) -> dict:
    """Calculate the share of personas among the opponents in the actual games of the personas."""
    conn = duckdb.connect(str(config.MAHJONG_DB_PATH), read_only=True)

    try:
        conn.register("targets", pd.DataFrame({"player_name": player_names}))
        df_counts = query.fetch_target_opponent_counts(conn)

    finally:
        conn.close()

    total_count, persona_count = df_counts.loc[0, ["total_opponent_seats", "target_opponent_seats"]].astype(int).tolist()

    return {"opponent_seat_count": total_count, "persona_opponent_seat_count": persona_count, "persona_opponent_ratio": persona_count / total_count}


def _compare_population(df_personas: pd.DataFrame) -> dict:
    """Compare the means and spreads of the personas with all players of the style space."""
    df_players = _project_styles(pd.read_parquet(config.PROCESS_METRICS_PATH))

    return {
        "player_count": len(df_players),
        "mean_relative_differences": {
            metric: float(df_personas[metric].mean() / df_players[metric].mean() - 1) for metric in config.PROCESS_METRICS_COLS
        },
        "sd_ratios": {
            metric: float(df_personas[metric].std() / df_players[metric].std()) for metric in config.PROCESS_METRICS_COLS + ["pc_1", "pc_2"]
        },
    }


def run_evaluation() -> None:
    """Evaluate the play style reproduction."""
    logging.info("Starting reproduction evaluation...")
    metadata = json.loads(config.FINETUNE_DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    persona_ids = list(metadata["personas"].keys())
    player_names = [metadata["personas"][persona_id]["player_name"] for persona_id in persona_ids]

    # Load the actual and agent metrics.
    df_human = _load_human_metrics(persona_ids, player_names)
    df_agents = _load_agent_metrics(persona_ids)
    df_personas = df_human.set_index("persona_id").loc[persona_ids]
    population_position = df_human.set_index("persona_id").loc["population", ["pc_1", "pc_2"]].to_numpy(dtype=float)

    # Split the games of the personas and agents into random halves.
    df_persona_agents = df_agents.loc[df_agents["persona_id"] != "base"].reset_index(drop=True)
    human_halves = _split_half_styles(config.MAHJONG_DB_PATH, player_names)
    agent_halves = _split_half_styles(config.MATCHES_DB_PATH, df_persona_agents["player_name"].tolist())

    # Analysis execution.
    df_reliability = _calculate_reliability(human_halves, agent_halves, df_persona_agents)
    df_metric_stats = _calculate_metric_stats(df_personas, df_agents).merge(df_reliability, on=["match", "method", "metric"])
    df_distance = _calculate_style_distance(df_personas, df_agents, population_position)
    df_environment_shift = _calculate_environment_shift(df_personas, df_agents)
    common_offsets, offset_distance_comparisons = _compare_offset_distance(df_personas, df_agents)
    df_cluster_agreement = _calculate_cluster_agreement(df_personas, df_agents)

    # Recalculate the rank correlations on the random personas.
    is_random = (df_personas["selection_category"] == "random").to_numpy()
    df_random_agents = df_persona_agents.loc[df_persona_agents["persona_id"].isin(df_personas.index[is_random])]
    df_random_reliability = _calculate_reliability(
        human_halves[:, :, is_random], agent_halves[:, :, df_random_agents.index], df_random_agents.reset_index(drop=True)
    )
    df_random_metric_stats = _calculate_metric_stats(df_personas.loc[is_random], df_agents).merge(
        df_random_reliability, on=["match", "method", "metric"]
    )

    # Test the distance to the persona against the base agent.
    noise_floors = _calculate_noise_floor(persona_ids, human_halves, agent_halves, df_persona_agents)
    distance_comparisons = {
        f"{match}_{method}": {
            "base_mean": float(df_condition["base_distance"].mean()),
            "agent_mean": float(df_condition["agent_distance"].mean()),
            "noise_floor": noise_floors[f"{match}_{method}"],
            "closer_persona_count": int((df_condition["agent_distance"] < df_condition["base_distance"]).sum()),
            **wilcoxon_test((df_condition["agent_distance"] - df_condition["base_distance"]).to_numpy()),
        }
        for match, method, df_condition in _iterate_conditions(df_distance)
    }

    for comparison, holm_p_value in zip(
        distance_comparisons.values(), adjust_holm([comparison["p_value"] for comparison in distance_comparisons.values()])
    ):
        comparison["holm_p_value"] = holm_p_value

    # Distance from the base agent to the base population.
    df_base = df_agents.loc[df_agents["persona_id"] == "base"]
    base_population_distances = {
        f"{match}_{method}": float(np.linalg.norm(position - population_position))
        for match, method, position in zip(df_base["match"], df_base["method"], df_base[["pc_1", "pc_2"]].to_numpy(dtype=float))
    }

    # Save Summary.
    config.RESULTS_REPRODUCTION_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "persona_count": len(persona_ids),
        "population_distance_mean": float(df_distance["population_distance"].mean()),
        "distance_comparisons": distance_comparisons,
        "common_offsets": common_offsets,
        "offset_distance_comparisons": offset_distance_comparisons,
        "base_population_distances": base_population_distances,
        "opponent_composition": _calculate_opponent_composition(player_names),
        "population_comparison": _compare_population(df_personas),
    }
    config.REPRODUCTION_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved reproduction summary to %s", config.REPRODUCTION_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_REPRODUCTION_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Actual metrics of each persona and the base population.
    df_human.to_csv(config.REPRODUCTION_HUMAN_METRICS_PATH, index=False)
    logging.info("Successfully saved reproduction human metrics to %s", config.REPRODUCTION_HUMAN_METRICS_PATH)

    # Metrics of each agent in each match and method.
    df_agents.to_csv(config.REPRODUCTION_AGENT_METRICS_PATH, index=False)
    logging.info("Successfully saved reproduction agent metrics to %s", config.REPRODUCTION_AGENT_METRICS_PATH)

    # Rank correlation, spread ratio, and reliability of each metric.
    df_metric_stats.to_csv(config.REPRODUCTION_METRIC_STATS_PATH, index=False)
    logging.info("Successfully saved reproduction metric stats to %s", config.REPRODUCTION_METRIC_STATS_PATH)

    # Rank correlation, spread ratio, and reliability of each metric on the random personas.
    df_random_metric_stats.to_csv(config.REPRODUCTION_RANDOM_METRIC_STATS_PATH, index=False)
    logging.info("Successfully saved reproduction random metric stats to %s", config.REPRODUCTION_RANDOM_METRIC_STATS_PATH)

    # Style space distance of each persona.
    df_distance.to_csv(config.REPRODUCTION_STYLE_DISTANCE_PATH, index=False)
    logging.info("Successfully saved reproduction style distance to %s", config.REPRODUCTION_STYLE_DISTANCE_PATH)

    # Change of each metric between the matches.
    df_environment_shift.to_csv(config.REPRODUCTION_ENVIRONMENT_SHIFT_PATH, index=False)
    logging.info("Successfully saved reproduction environment shift to %s", config.REPRODUCTION_ENVIRONMENT_SHIFT_PATH)

    # Cluster agreement of each selection group.
    df_cluster_agreement.to_csv(config.REPRODUCTION_CLUSTER_AGREEMENT_PATH, index=False)
    logging.info("Successfully saved reproduction cluster agreement to %s", config.REPRODUCTION_CLUSTER_AGREEMENT_PATH)


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Evaluation process execution.
    run_evaluation()
