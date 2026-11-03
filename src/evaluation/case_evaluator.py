import argparse
import json
import logging
from typing import Any, cast

from mjx import Observation, State
import numpy as np
import pandas as pd
import torch
from tqdm.rich import tqdm

import src.config as config
from src.data.dataset_builder import _get_json_path
from src.evaluation.imitation_evaluator import _create_test_loaders
from src.model.dataset_loader import DatasetLoader
from src.model.policy_network import load_policy_network, PolicyNetwork
import src.utils as utils


def _select_representatives(metadata: dict) -> dict[str, dict]:
    """Select the persona with the highest membership probability in each cluster."""
    df_targets = pd.read_csv(config.TARGET_PERSONAS_PATH)
    persona_ids = {persona["player_name"]: persona_id for persona_id, persona in metadata["personas"].items()}
    prob_cols = sorted(col for col in df_targets.columns if col.startswith("prob_cluster_"))
    representatives = {}

    for cluster_id, prob_col in enumerate(prob_cols):
        target = df_targets.iloc[df_targets[prob_col].argmax()]
        representatives[persona_ids[target["player_name"]]] = {
            "cluster_id": cluster_id,
            "player_name": target["player_name"],
            "membership_probability": float(target[prob_col]),
        }

    return representatives


@torch.no_grad()
def _calculate_action_probabilities(model: PolicyNetwork, loader: DatasetLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the action probabilities of each decision."""
    probabilities = []
    actions = []
    keys = []

    for states, batch_actions, legal_actions, batch_keys in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(states, legal_actions)

        probabilities.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        actions.append(batch_actions.cpu().numpy())
        keys.append(loader.decode_keys(batch_keys).ravel())

    return np.concatenate(probabilities), np.concatenate(actions), np.concatenate(keys)


def _load_observation(game_id: str, key: np.void) -> Observation:
    """Replay the observation of a decision from the game log."""
    line = _get_json_path(game_id).read_text(encoding="utf-8").splitlines()[key["round_index"]]
    cpp_observation, _ = cast(Any, State(line)._cpp_obj).past_decisions()[key["decision_index"]]

    return Observation._from_cpp_obj(cpp_observation)


def _select_decision(
    scores: np.ndarray, score_name: str, persona_id: str, model_persona_ids: list[str], decisions: dict, probabilities: dict, df_games: pd.DataFrame
) -> tuple[dict, list[dict]]:
    """Select the highest-scoring decision that the own model predicts and record its action probabilities."""
    actions, keys = decisions[persona_id]
    is_predicted = probabilities[persona_id, persona_id].argmax(axis=1) == actions
    index = int(np.where(is_predicted, scores, -np.inf).argmax())
    game_id = str(df_games.loc[int(keys[index]["game_index"]), "game_id"])
    observation = _load_observation(game_id, keys[index])
    decision = {
        "game_id": game_id,
        **{field_name: int(keys[index][field_name]) for field_name, _ in config.DECISION_KEY_DTYPE[1:]},
        "action_id": int(actions[index]),
        score_name: float(scores[index]),
        "observation": json.loads(observation.to_json()),
    }

    # Record the probabilities of the legal actions.
    rows = [
        {
            "persona_id": persona_id,
            "model_persona_id": model_persona_id,
            "action_id": int(action_id),
            "probability": float(probabilities[model_persona_id, persona_id][index, action_id]),
        }
        for model_persona_id in model_persona_ids
        for action_id in np.flatnonzero(observation.action_mask()[: config.NUM_ACTIONS])
    ]

    return decision, rows


def run_evaluation(device: torch.device) -> None:
    """Evaluate the cases of the representative personas."""
    logging.info("Starting case evaluation...")
    metadata = json.loads(config.FINETUNE_DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    representatives = _select_representatives(metadata)
    persona_ids = list(representatives)
    loaders = _create_test_loaders({**metadata, "personas": {persona_id: metadata["personas"][persona_id] for persona_id in persona_ids}}, device)

    # Calculate the action probabilities of each model.
    method = next(iter(config.FINETUNE_METHODS_MAPPING))
    models = [("base", "base")] + [(method, persona_id) for persona_id in persona_ids]
    probabilities = {}
    decisions = {}

    for model_method, model_persona_id in tqdm(models, desc="Evaluating models", unit="model"):
        if model_method == "base":
            model = load_policy_network(metadata["state_shape"], device)

        else:
            model = load_policy_network(metadata["state_shape"], device, model_method, model_persona_id)

        for persona_id, loader in loaders.items():
            persona_probabilities, actions, keys = _calculate_action_probabilities(model, loader)
            probabilities[model_persona_id, persona_id] = persona_probabilities
            decisions[persona_id] = (actions, keys)

    # Score the decisions by the own-model margin on the actual action.
    df_games = pd.read_parquet(config.FINETUNE_SPLIT_GAMES_PATH).drop_duplicates("game_index").set_index("game_index")
    decision_differences = {}
    rows = []

    for persona_id in persona_ids:
        actions, _ = decisions[persona_id]
        actual = {model_persona_id: probabilities[model_persona_id, persona_id][np.arange(len(actions)), actions] for model_persona_id in persona_ids}
        margins = actual[persona_id] - np.max(
            [actual[model_persona_id] for model_persona_id in persona_ids if model_persona_id != persona_id], axis=0
        )
        decision_differences[persona_id], persona_rows = _select_decision(
            margins, "probability_margin", persona_id, ["base"] + persona_ids, decisions, probabilities, df_games
        )
        rows.extend(persona_rows)

    # Save Summary.
    config.RESULTS_CASE_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"representatives": representatives, "decision_differences": decision_differences}
    config.CASE_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info("Successfully saved case summary to %s", config.CASE_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_CASE_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Action probabilities on the selected decisions.
    pd.DataFrame(rows).to_csv(config.CASE_DECISION_DIFFERENCE_PATH, index=False)
    logging.info("Successfully saved case decision difference to %s", config.CASE_DECISION_DIFFERENCE_PATH)


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, required=True)
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Evaluation process execution.
    run_evaluation(torch.device(args.device))
