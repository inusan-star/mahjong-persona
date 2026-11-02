import json
import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import src.config as config
import src.db.db_query as query
from src.evaluation.reproduction_evaluator import _iterate_conditions
from src.evaluation.statistics_utils import adjust_holm, partial_spearman_test, spearman_test, split_half_reliability, split_half_statistics
import src.utils as utils


def _get_agent_players(persona_ids: list[str]) -> pd.DataFrame:
    """Get the player names of the persona agents and the base agent in each match and method."""
    frames = []

    for match in config.MATCH_TARGETS_MAPPING:
        for method in config.FINETUNE_METHODS_MAPPING:
            match_name = match if match == "base_opponent" else f"{match}_{method}"
            prefix = f"{method}/" if match == "base_opponent" else ""
            player_names = [f"{match_name}:{prefix}{persona_id}" for persona_id in persona_ids] + [f"{match_name}:base"]
            frames.append(pd.DataFrame({"match": match, "method": method, "persona_id": persona_ids + ["base"], "player_name": player_names}))

    return pd.concat(frames, ignore_index=True)


def _load_game_results(db_path: Path, player_names: list[str]) -> pd.DataFrame:
    """Load the rank and final score of each game of the players."""
    conn = duckdb.connect(str(db_path), read_only=True)

    try:
        conn.register("targets", pd.DataFrame({"player_name": player_names}))
        df_games = query.fetch_target_game_results(conn)

    finally:
        conn.close()

    return df_games


def _summarize_strength(df_players: pd.DataFrame, df_games: pd.DataFrame) -> pd.DataFrame:
    """Append the game count, average rank, and average final score of each player."""
    df_strength = df_games.groupby("player_name").agg(total_games=("rank", "size"), avg_rank=("rank", "mean"), avg_score=("final_score", "mean"))

    return df_players.join(df_strength, on="player_name")


def _split_half_strength(df_games: pd.DataFrame, player_names: list[str]) -> np.ndarray:
    """Calculate the average rank and final score of each player on random halves of the games."""
    df_games = df_games.loc[df_games["player_name"].isin(player_names)]
    group_codes = pd.Index(player_names).get_indexer(pd.Index(df_games["player_name"]))
    values = np.column_stack([np.ones(len(df_games)), df_games["rank"], df_games["final_score"]])

    # Average the rank and final score of each half by its game count.
    return split_half_statistics(group_codes, values, lambda sums: sums[:, 1:] / sums[:, :1])


def _calculate_strength_stats(
    df_human: pd.DataFrame, df_agents: pd.DataFrame, df_human_games: pd.DataFrame, df_agent_games: pd.DataFrame
) -> pd.DataFrame:
    """Calculate the rank correlation and noise ceiling of each strength metric."""
    df_personas = df_human.set_index("persona_id")
    human_reliabilities = split_half_reliability(_split_half_strength(df_human_games, df_human["player_name"].tolist()))
    df_persona_agents = df_agents.loc[df_agents["persona_id"] != "base"].reset_index(drop=True)
    agent_halves = _split_half_strength(df_agent_games, df_persona_agents["player_name"].tolist())
    rows = []

    for match, method, df_condition in _iterate_conditions(df_persona_agents):
        agent_reliabilities = split_half_reliability(agent_halves[:, :, df_condition.index])
        df_condition = df_condition.set_index("persona_id").loc[df_personas.index]

        for metric, human_reliability, agent_reliability in zip(config.STRENGTH_METRICS_MAPPING, human_reliabilities, agent_reliabilities):
            correlation = spearman_test(df_personas[metric].to_numpy(dtype=float), df_condition[metric].to_numpy(dtype=float))

            rows.append(
                {
                    "match": match,
                    "method": method,
                    "metric": metric,
                    "spearman_correlation": correlation["correlation"],
                    "p_value": correlation["p_value"],
                    "human_reliability": float(human_reliability),
                    "agent_reliability": float(agent_reliability),
                    "noise_ceiling": float(np.sqrt(human_reliability * agent_reliability)),
                }
            )

    df = pd.DataFrame(rows)
    df.insert(5, "holm_p_value", np.array(adjust_holm(df["p_value"].tolist())))

    return df


def _calculate_partial_strength_stats(df_human: pd.DataFrame, df_agents: pd.DataFrame) -> pd.DataFrame:
    """Calculate the partial rank correlation of each strength metric given the style position."""
    df_personas = df_human.set_index("persona_id")
    df_pca = pd.read_parquet(config.PCA_FEATURES_PATH).set_index("player_name")
    human_positions = df_pca.loc[df_personas["player_name"], ["pc_1", "pc_2"]].to_numpy(dtype=float)
    rows = []

    for match, method, df_condition in _iterate_conditions(df_agents):
        df_condition = df_condition.set_index("persona_id").loc[df_personas.index]

        for metric in config.STRENGTH_METRICS_MAPPING:
            correlation = partial_spearman_test(
                df_personas[metric].to_numpy(dtype=float), df_condition[metric].to_numpy(dtype=float), human_positions
            )
            rows.append(
                {
                    "match": match,
                    "method": method,
                    "metric": metric,
                    "partial_correlation": correlation["correlation"],
                    "p_value": correlation["p_value"],
                }
            )

    df = pd.DataFrame(rows)
    df.insert(5, "holm_p_value", np.array(adjust_holm(df["p_value"].tolist())))

    return df


def run_evaluation() -> None:
    """Evaluate the strength transfer."""
    logging.info("Starting skill evaluation...")
    metadata = json.loads(config.FINETUNE_DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    persona_ids = list(metadata["personas"].keys())
    player_names = [metadata["personas"][persona_id]["player_name"] for persona_id in persona_ids]
    df_targets = pd.read_csv(config.TARGET_PERSONAS_PATH).set_index("player_name")

    # Load the actual and agent strength.
    df_personas = pd.DataFrame(
        {"persona_id": persona_ids, "player_name": player_names, "selection_category": df_targets.loc[player_names, "selection_category"].to_numpy()}
    )
    df_agent_players = _get_agent_players(persona_ids)
    df_human_games = _load_game_results(config.MAHJONG_DB_PATH, player_names)
    df_agent_games = _load_game_results(config.MATCHES_DB_PATH, df_agent_players["player_name"].unique().tolist())
    df_human = _summarize_strength(df_personas, df_human_games)
    df_agents = _summarize_strength(df_agent_players, df_agent_games)

    # Analysis execution.
    df_strength_stats = _calculate_strength_stats(df_human, df_agents, df_human_games, df_agent_games)
    df_partial_strength_stats = _calculate_partial_strength_stats(df_human, df_agents)

    # Recalculate the rank correlations on the random personas.
    df_random_human = df_human.loc[df_human["selection_category"] == "random"]
    df_random_agents = df_agents.loc[df_agents["persona_id"].isin(df_random_human["persona_id"])]
    df_random_strength_stats = _calculate_strength_stats(df_random_human, df_random_agents, df_human_games, df_agent_games)
    df_random_partial_strength_stats = _calculate_partial_strength_stats(df_random_human, df_random_agents)

    # Mean strength of the base agent and the persona agents.
    condition_strengths = {}

    for match, method, df_condition in _iterate_conditions(df_agents):
        is_base = df_condition["persona_id"] == "base"
        condition_strengths[f"{match}_{method}"] = {
            **{f"base_{metric}": float(df_condition.loc[is_base, metric].iloc[0]) for metric in config.STRENGTH_METRICS_MAPPING},
            **{f"agent_{metric}": float(df_condition.loc[~is_base, metric].mean()) for metric in config.STRENGTH_METRICS_MAPPING},
        }

    # Save Summary.
    config.RESULTS_SKILL_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "persona_count": len(persona_ids),
        **{f"human_{metric}": float(df_human[metric].mean()) for metric in config.STRENGTH_METRICS_MAPPING},
        "condition_strengths": condition_strengths,
    }
    config.SKILL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved skill summary to %s", config.SKILL_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_SKILL_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Actual strength of each persona.
    df_human.to_csv(config.SKILL_HUMAN_STRENGTH_PATH, index=False)
    logging.info("Successfully saved skill human strength to %s", config.SKILL_HUMAN_STRENGTH_PATH)

    # Strength of each agent in each match and method.
    df_agents.to_csv(config.SKILL_AGENT_STRENGTH_PATH, index=False)
    logging.info("Successfully saved skill agent strength to %s", config.SKILL_AGENT_STRENGTH_PATH)

    # Rank correlation and reliability of each strength metric.
    df_strength_stats.to_csv(config.SKILL_STRENGTH_STATS_PATH, index=False)
    logging.info("Successfully saved skill strength stats to %s", config.SKILL_STRENGTH_STATS_PATH)

    # Partial rank correlation of each strength metric.
    df_partial_strength_stats.to_csv(config.SKILL_PARTIAL_STRENGTH_STATS_PATH, index=False)
    logging.info("Successfully saved skill partial strength stats to %s", config.SKILL_PARTIAL_STRENGTH_STATS_PATH)

    # Rank correlation and reliability of each strength metric on the random personas.
    df_random_strength_stats.to_csv(config.SKILL_RANDOM_STRENGTH_STATS_PATH, index=False)
    logging.info("Successfully saved skill random strength stats to %s", config.SKILL_RANDOM_STRENGTH_STATS_PATH)

    # Partial rank correlation of each strength metric on the random personas.
    df_random_partial_strength_stats.to_csv(config.SKILL_RANDOM_PARTIAL_STRENGTH_STATS_PATH, index=False)
    logging.info("Successfully saved skill random partial strength stats to %s", config.SKILL_RANDOM_PARTIAL_STRENGTH_STATS_PATH)


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Evaluation process execution.
    run_evaluation()
