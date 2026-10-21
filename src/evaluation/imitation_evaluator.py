import argparse
import json
import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn.functional as F
from tqdm.rich import tqdm

import src.config as config
from src.model.dataset_loader import DatasetLoader
from src.model.policy_network import load_policy_network, PolicyNetwork
import src.utils as utils


def _create_test_loaders(metadata: dict, device: torch.device) -> dict[str, DatasetLoader]:
    """Create test loaders of all personas."""
    return {
        persona_id: DatasetLoader(
            config.FINETUNE_DATASET_DIR / persona_id / "test",
            persona_metadata["splits"]["test"]["shard_sizes"],
            metadata["state_shape"],
            config.EVALUATION_BATCH_SIZE,
            False,
            device,
        )
        for persona_id, persona_metadata in metadata["personas"].items()
    }


@torch.no_grad()
def _calculate_decision_losses(model: PolicyNetwork, loaders: dict[str, DatasetLoader]) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate the loss of each decision of all personas."""
    losses = []
    keys = []

    for loader in loaders.values():
        for states, actions, legal_actions, batch_keys in loader:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(states, legal_actions)

            losses.append(F.cross_entropy(logits.float(), actions, reduction="none"))
            keys.append(batch_keys)

    return torch.cat(losses), torch.cat(keys)


def _calculate_game_losses(device: torch.device) -> pd.DataFrame:
    """Calculate the loss sums of each model, persona, and game."""
    metadata = json.loads(config.FINETUNE_DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    loaders = _create_test_loaders(metadata, device)
    persona_ids = list(loaders.keys())
    models = [("base", "base")] + [(method, persona_id) for method in config.FINETUNE_METHODS_MAPPING for persona_id in persona_ids]

    loss_sums = []
    group_indices = None
    groups = np.empty((0, 2), dtype=np.int64)
    decision_counts = np.empty(0, dtype=np.int64)

    # Evaluate each model on the test splits of all personas.
    for model_method, model_persona_id in tqdm(models, desc="Evaluating models", unit="model"):
        if model_method == "base":
            model = load_policy_network(metadata["state_shape"], device)

        else:
            model = load_policy_network(metadata["state_shape"], device, model_method, model_persona_id)

        losses, keys = _calculate_decision_losses(model, loaders)

        # Group decisions by persona and game.
        if group_indices is None:
            persona_indices = np.repeat(np.arange(len(persona_ids)), [loader.sample_count for loader in loaders.values()])
            game_indices = next(iter(loaders.values())).decode_keys(keys)["game_index"].ravel()
            groups, inverse = np.unique(np.stack([persona_indices, game_indices], axis=1), axis=0, return_inverse=True)
            decision_counts = np.bincount(inverse.ravel())
            group_indices = torch.from_numpy(inverse.ravel()).to(device)

        loss_sum = torch.zeros(len(groups), dtype=torch.float64, device=device).index_add_(0, group_indices, losses.double())
        loss_sums.append(loss_sum.cpu().numpy())

    return pd.DataFrame(
        {
            "model_method": np.repeat([model_method for model_method, _ in models], len(groups)),
            "model_persona_id": np.repeat([model_persona_id for _, model_persona_id in models], len(groups)),
            "persona_id": np.tile(np.array(persona_ids)[groups[:, 0]], len(models)),
            "game_index": np.tile(groups[:, 1], len(models)),
            "decision_count": np.tile(decision_counts, len(models)),
            "loss_sum": np.concatenate(loss_sums),
        }
    )


def _load_game_losses(device: torch.device) -> pd.DataFrame:
    """Load the loss sums of each model, persona, and game."""
    # Calculate loss sums if not cached.
    if not config.IMITATION_GAME_LOSSES_PATH.exists():
        df = _calculate_game_losses(device)
        config.IMITATION_GAME_LOSSES_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(config.IMITATION_GAME_LOSSES_PATH, index=False)
        logging.info("Successfully saved imitation game losses to %s", config.IMITATION_GAME_LOSSES_PATH)

    logging.info("Loading imitation game losses from %s...", config.IMITATION_GAME_LOSSES_PATH)

    return pd.read_parquet(config.IMITATION_GAME_LOSSES_PATH)


def _test_wilcoxon(differences: np.ndarray) -> dict:
    """Test paired differences by the Wilcoxon signed-rank test."""
    differences = differences[~np.isnan(differences)]

    # Treat no difference as no evidence.
    if not np.any(differences != 0):
        return {"statistic": float("nan"), "p_value": 1.0}

    result = cast(Any, stats.wilcoxon(differences))

    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def _adjust_holm(p_values: list[float]) -> list[float]:
    """Adjust p-values by the Holm method."""
    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate((len(p_values) - np.arange(len(p_values))) * np.asarray(p_values)[order])
    holm_p_values = np.empty(len(p_values))
    holm_p_values[order] = np.minimum(adjusted, 1.0)

    return holm_p_values.tolist()


def _calculate_persona_stats(stats_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine the test accuracy and perplexity of each persona."""
    df_first = next(iter(stats_frames.values()))
    df = df_first.loc[:, ["persona_id", "player_name", "selection_category"]]
    df["base_test_accuracy"] = df_first["base_test_accuracy"].to_numpy()
    df["base_test_perplexity"] = np.exp(df_first["base_test_loss"].to_numpy())

    for method, df_method in stats_frames.items():
        df[f"{method}_test_accuracy"] = df_method["test_accuracy"].to_numpy()
        df[f"{method}_test_perplexity"] = np.exp(df_method["test_loss"].to_numpy())

    return df


def _calculate_category_accuracy(category_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Calculate the test accuracy of each action category and test the changes."""
    df_first = next(iter(category_frames.values()))
    categories = list(config.ACTION_CATEGORY_RANGES.keys())
    test_counts = df_first.groupby("action_category")["test_count"].sum().reindex(categories)
    df = pd.DataFrame({"action_category": categories, "test_count": test_counts.to_numpy()})

    # Pool correct counts over all personas.
    for name, df_method, accuracy_col in [("base", df_first, "base_test_accuracy")] + [
        (method, df_method, "test_accuracy") for method, df_method in category_frames.items()
    ]:
        correct_counts = (df_method[accuracy_col] * df_method["test_count"]).groupby(df_method["action_category"]).sum().reindex(categories)
        df[f"{name}_test_accuracy"] = (correct_counts / test_counts).to_numpy()

    # Test the changes of persona accuracy from the base model.
    p_value_cols = []

    for method, df_method in category_frames.items():
        persona_groups = dict(tuple(df_method.groupby("action_category")))
        df[f"{method}_p_value"] = [
            _test_wilcoxon((persona_groups[category]["test_accuracy"] - persona_groups[category]["base_test_accuracy"]).to_numpy())["p_value"]
            for category in categories
        ]
        p_value_cols.append(f"{method}_p_value")

    holm_p_values = np.reshape(_adjust_holm(df[p_value_cols].to_numpy().ravel(order="F").tolist()), (len(p_value_cols), -1))

    for col, values in zip(p_value_cols, holm_p_values):
        df[col.replace("p_value", "holm_p_value")] = values

    return df


def _calculate_cross_persona_perplexity(df_games: pd.DataFrame) -> pd.DataFrame:
    """Calculate the test perplexity of each model and persona."""
    df = df_games.groupby(["model_method", "model_persona_id", "persona_id"], sort=False)[["decision_count", "loss_sum"]].sum().reset_index()
    df["perplexity"] = np.exp(df["loss_sum"] / df["decision_count"])

    return df.loc[:, ["model_method", "model_persona_id", "persona_id", "perplexity"]]


def _calculate_model_comparison(df_cross: pd.DataFrame, persona_ids: list[str]) -> pd.DataFrame:
    """Compare the own model with the base model and the other persona models."""
    df_base = df_cross[df_cross["model_method"] == "base"]
    base_values = df_base.set_index("persona_id")["perplexity"].reindex(persona_ids).to_numpy()
    frames = []

    for method in config.FINETUNE_METHODS_MAPPING:
        df_method = df_cross[df_cross["model_method"] == method]
        matrix = df_method.pivot(index="model_persona_id", columns="persona_id", values="perplexity").loc[persona_ids, persona_ids].to_numpy()

        # Average the other persona models by the geometric mean.
        own_values = np.diag(matrix)
        other_values = np.exp((np.log(matrix).sum(axis=0) - np.log(own_values)) / (len(persona_ids) - 1))

        frames.append(
            pd.DataFrame(
                {
                    "method": method,
                    "persona_id": persona_ids,
                    "base_perplexity": base_values,
                    "other_perplexity": other_values,
                    "own_perplexity": own_values,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def _calculate_stylometry_accuracy(df_games: pd.DataFrame, persona_ids: list[str]) -> pd.DataFrame:
    """Calculate the stylometry accuracy over the numbers of games."""
    rows = []

    for method in config.FINETUNE_METHODS_MAPPING:
        persona_groups = dict(tuple(df_games[df_games["model_method"] == method].groupby("persona_id")))
        correct_ratios: dict[int, list[float]] = {game_count: [] for game_count in config.STYLOMETRY_GAME_COUNTS}

        for persona_index, persona_id in enumerate(persona_ids):
            # Arrange the game losses of each model.
            game_losses = persona_groups[persona_id].pivot(index="game_index", columns="model_persona_id", values="loss_sum")[persona_ids].to_numpy()
            game_order = np.random.default_rng((config.RANDOM_SEED, persona_index)).permutation(len(game_losses))

            # Identify the model with the lowest loss in each group of games.
            for game_count in config.STYLOMETRY_GAME_COUNTS:
                group_count = len(game_losses) // game_count
                group_losses = game_losses[game_order[: group_count * game_count].reshape(group_count, game_count)].sum(axis=1)
                correct_ratios[game_count].append(float((group_losses.argmin(axis=1) == persona_index).mean()))

        # Calculate 95% confidence intervals by resampling personas.
        rng = np.random.default_rng(config.RANDOM_SEED)
        resample_indices = rng.integers(0, len(persona_ids), (config.BOOTSTRAP_RESAMPLES, len(persona_ids)))

        for game_count, ratios in correct_ratios.items():
            ratio_array = np.asarray(ratios)
            ci_lower, ci_upper = np.percentile(ratio_array[resample_indices].mean(axis=1), [2.5, 97.5])
            rows.append(
                {
                    "method": method,
                    "game_count": game_count,
                    "accuracy": float(ratio_array.mean()),
                    "ci_lower": float(ci_lower),
                    "ci_upper": float(ci_upper),
                }
            )

    return pd.DataFrame(rows)


def run_evaluation(device: torch.device) -> None:
    """Evaluate the action imitation."""
    logging.info("Starting imitation evaluation...")

    # Load training results and game losses.
    stats_frames = {
        method: pd.read_csv(Path(str(config.FINETUNE_TRAINING_STATS_PATH).format(method=method))) for method in config.FINETUNE_METHODS_MAPPING
    }
    category_frames = {
        method: pd.read_csv(Path(str(config.FINETUNE_TRAINING_CATEGORY_ACCURACY_PATH).format(method=method)))
        for method in config.FINETUNE_METHODS_MAPPING
    }
    df_games = _load_game_losses(device)
    persona_ids = next(iter(stats_frames.values()))["persona_id"].tolist()

    # Analysis execution.
    df_persona_stats = _calculate_persona_stats(stats_frames)
    df_category_accuracy = _calculate_category_accuracy(category_frames)
    df_cross = _calculate_cross_persona_perplexity(df_games)
    df_model_comparison = _calculate_model_comparison(df_cross, persona_ids)
    df_stylometry = _calculate_stylometry_accuracy(df_games, persona_ids)

    # Test the changes from the base model.
    base_comparisons = {
        f"{method}_{metric}": {
            "base_mean": float(df_persona_stats[f"base_test_{metric}"].mean()),
            "mean": float(df_persona_stats[f"{method}_test_{metric}"].mean()),
            "improved_persona_count": int(
                (sign * (df_persona_stats[f"{method}_test_{metric}"] - df_persona_stats[f"base_test_{metric}"]).to_numpy() > 0).sum()
            ),
            **_test_wilcoxon((df_persona_stats[f"{method}_test_{metric}"] - df_persona_stats[f"base_test_{metric}"]).to_numpy()),
        }
        for metric, sign in [("accuracy", 1), ("perplexity", -1)]
        for method in config.FINETUNE_METHODS_MAPPING
    }

    for comparison, holm_p_value in zip(base_comparisons.values(), _adjust_holm([comparison["p_value"] for comparison in base_comparisons.values()])):
        comparison["holm_p_value"] = holm_p_value

    # Test the own and other persona models.
    model_comparisons = {
        f"{method}_{name}_vs_{reference}": {
            f"{reference}_mean": float(df_method[f"{reference}_perplexity"].mean()),
            f"{name}_mean": float(df_method[f"{name}_perplexity"].mean()),
            "lower_persona_count": int((df_method[f"{name}_perplexity"] < df_method[f"{reference}_perplexity"]).sum()),
            **_test_wilcoxon((df_method[f"{name}_perplexity"] - df_method[f"{reference}_perplexity"]).to_numpy()),
        }
        for method, df_method in df_model_comparison.groupby("method", sort=False)
        for name, reference in [("own", "other"), ("other", "base")]
    }

    for comparison, holm_p_value in zip(
        model_comparisons.values(), _adjust_holm([comparison["p_value"] for comparison in model_comparisons.values()])
    ):
        comparison["holm_p_value"] = holm_p_value

    # Check the losses against the training results.
    loss_differences = {}

    for method, df_stats in stats_frames.items():
        df_method = df_model_comparison.loc[df_model_comparison["method"] == method]
        loss_differences["base"] = float(np.abs(np.log(df_method["base_perplexity"].to_numpy()) - df_stats["base_test_loss"].to_numpy()).max())
        loss_differences[method] = float(np.abs(np.log(df_method["own_perplexity"].to_numpy()) - df_stats["test_loss"].to_numpy()).max())

    # Save Summary.
    config.RESULTS_IMITATION_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "persona_count": len(persona_ids),
        "test_game_count": int(len(df_games[df_games["model_method"] == "base"])),
        "test_sample_count": int(df_games[df_games["model_method"] == "base"]["decision_count"].sum()),
        "max_test_loss_differences": loss_differences,
        "base_comparisons": base_comparisons,
        "model_comparisons": model_comparisons,
        "stylometry_chance_accuracy": 1 / len(persona_ids),
    }
    config.IMITATION_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved imitation summary to %s", config.IMITATION_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_IMITATION_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Test accuracy and perplexity of each persona.
    df_persona_stats.to_csv(config.IMITATION_PERSONA_STATS_PATH, index=False)
    logging.info("Successfully saved imitation persona stats to %s", config.IMITATION_PERSONA_STATS_PATH)

    # Test accuracy of each action category.
    df_category_accuracy.to_csv(config.IMITATION_CATEGORY_ACCURACY_PATH, index=False)
    logging.info("Successfully saved imitation category accuracy to %s", config.IMITATION_CATEGORY_ACCURACY_PATH)

    # Test perplexity of each model and persona.
    df_cross.to_csv(config.IMITATION_CROSS_PERSONA_PERPLEXITY_PATH, index=False)
    logging.info("Successfully saved imitation cross-persona perplexity to %s", config.IMITATION_CROSS_PERSONA_PERPLEXITY_PATH)

    # Test perplexity of the base, other, and own models of each persona.
    df_model_comparison.to_csv(config.IMITATION_MODEL_COMPARISON_PATH, index=False)
    logging.info("Successfully saved imitation model comparison to %s", config.IMITATION_MODEL_COMPARISON_PATH)

    # Stylometry accuracy of each method and game count.
    df_stylometry.to_csv(config.IMITATION_STYLOMETRY_ACCURACY_PATH, index=False)
    logging.info("Successfully saved imitation stylometry accuracy to %s", config.IMITATION_STYLOMETRY_ACCURACY_PATH)


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, required=True)
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Evaluation process execution.
    run_evaluation(torch.device(args.device))
