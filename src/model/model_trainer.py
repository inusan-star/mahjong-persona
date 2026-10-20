import argparse
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.rich import tqdm

import src.config as config
from src.model.dataset_loader import DatasetLoader
from src.model.policy_network import load_policy_network, PolicyNetwork
import src.utils as utils


def _create_loaders(
    dataset_dir: Path,
    split_metadata: dict,
    state_shape: list[int],
    device: torch.device,
) -> dict[str, DatasetLoader]:
    """Create loaders of the train, valid, and test splits."""
    return {
        split_name: DatasetLoader(
            dataset_dir / split_name,
            metadata["shard_sizes"],
            state_shape,
            config.BATCH_SIZE,
            split_name == "train",
            device,
        )
        for split_name, metadata in split_metadata.items()
    }


@torch.no_grad()
def _evaluate(model: PolicyNetwork, loader: DatasetLoader) -> dict:
    """Evaluate the loss and accuracy of each action and action category."""
    model.eval()
    device = next(model.parameters()).device
    loss_sum = torch.zeros((), device=device)
    action_counts = torch.zeros(config.NUM_ACTIONS, device=device)
    action_corrects = torch.zeros(config.NUM_ACTIONS, device=device)

    for states, actions, legal_actions, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(states, legal_actions)

        loss_sum += F.cross_entropy(logits.float(), actions, reduction="sum")
        action_counts += torch.bincount(actions, minlength=config.NUM_ACTIONS)
        action_corrects += torch.bincount(actions, weights=(logits.argmax(dim=1) == actions).float(), minlength=config.NUM_ACTIONS)

    # Aggregate actions into action categories.
    category_counts = torch.stack([action_counts[start:end].sum() for start, end in config.ACTION_CATEGORY_RANGES.values()])
    category_corrects = torch.stack([action_corrects[start:end].sum() for start, end in config.ACTION_CATEGORY_RANGES.values()])

    return {
        "loss": loss_sum.item() / loader.sample_count,
        "accuracy": action_corrects.sum().item() / loader.sample_count,
        "action_counts": action_counts.cpu().numpy(),
        "action_accuracies": (action_corrects / action_counts).cpu().numpy(),
        "category_counts": category_counts.cpu().numpy(),
        "category_accuracies": (category_corrects / category_counts).cpu().numpy(),
    }


def _save_trainable_state(model: PolicyNetwork, checkpoint_path: Path) -> None:
    """Save the trainable parameters of the model."""
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    torch.save({name: tensor for name, tensor in model.state_dict().items() if name in trainable_names}, checkpoint_path)


def _train_model(
    model: PolicyNetwork,
    loaders: dict[str, DatasetLoader],
    learning_rate: float,
    checkpoint_path: Path,
    description: str,
) -> list[dict]:
    """Train the model with early stopping on the valid loss."""
    device = next(model.parameters()).device
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameter_groups = [
        {"params": [parameter for parameter in parameters if parameter.ndim >= 2], "weight_decay": config.WEIGHT_DECAY},
        {"params": [parameter for parameter in parameters if parameter.ndim < 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(parameter_groups, lr=learning_rate, fused=True)

    history = []
    best_loss = math.inf
    stale_epoch_count = 0

    # Evaluate the initial model as epoch 0.
    for epoch in range(config.MAX_EPOCHS + 1):
        start_time = time.time()
        record = {"epoch": epoch, "train_loss": math.nan, "train_accuracy": math.nan}

        # Train for an epoch.
        if epoch > 0:
            model.train()
            loaders["train"].set_epoch(epoch)
            loss_sum = torch.zeros((), device=device)
            correct_count = torch.zeros((), device=device)

            for states, actions, legal_actions, _ in tqdm(
                loaders["train"],
                desc=f"{description}, epoch {epoch}",
                unit="batch",
                leave=False,
            ):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(states, legal_actions)

                loss = F.cross_entropy(logits.float(), actions)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, config.GRADIENT_CLIP_NORM)
                optimizer.step()

                loss_sum += loss.detach() * len(actions)
                correct_count += (logits.argmax(dim=1) == actions).sum()

            record["train_loss"] = loss_sum.item() / loaders["train"].sample_count
            record["train_accuracy"] = correct_count.item() / loaders["train"].sample_count

        # Evaluate the valid split.
        valid_metrics = _evaluate(model, loaders["valid"])
        history.append(
            {**record, "valid_loss": valid_metrics["loss"], "valid_accuracy": valid_metrics["accuracy"], "seconds": time.time() - start_time}
        )
        logging.info("%s, epoch %d: valid loss %.4f, valid accuracy %.4f.", description, epoch, valid_metrics["loss"], valid_metrics["accuracy"])

        # Save the best model and stop early when the valid loss stops improving.
        if valid_metrics["loss"] < best_loss:
            best_loss = valid_metrics["loss"]
            stale_epoch_count = 0
            _save_trainable_state(model, checkpoint_path)

        else:
            stale_epoch_count += 1

            if stale_epoch_count >= config.EARLY_STOPPING_PATIENCE:
                break

    # Restore the best model.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=False)

    return history


def _prepare_persona(
    model: PolicyNetwork,
    initial_state: dict,
    metadata: dict,
    persona_id: str,
    device: torch.device,
) -> dict[str, DatasetLoader]:
    """Reset the model and create the loaders of a persona."""
    torch.manual_seed(config.RANDOM_SEED)
    model.load_state_dict(initial_state)

    return _create_loaders(
        config.FINETUNE_DATASET_DIR / persona_id,
        metadata["personas"][persona_id]["splits"],
        metadata["state_shape"],
        device,
    )


def _get_settings(learning_rate: float) -> dict:
    """Get the model and training settings."""
    return {
        "model_dim": config.MODEL_DIM,
        "num_heads": config.NUM_HEADS,
        "num_layers": config.NUM_LAYERS,
        "ffn_dim": config.FFN_DIM,
        "dropout": config.DROPOUT,
        "batch_size": config.BATCH_SIZE,
        "learning_rate": learning_rate,
        "weight_decay": config.WEIGHT_DECAY,
        "gradient_clip_norm": config.GRADIENT_CLIP_NORM,
        "max_epochs": config.MAX_EPOCHS,
        "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
        "random_seed": config.RANDOM_SEED,
    }


def _get_runtime(device: torch.device) -> dict:
    """Get the runtime environment."""
    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
    }


def run_base_training(device: torch.device) -> None:
    """Train the base model."""
    logging.info("Starting base model training...")
    torch.manual_seed(config.RANDOM_SEED)
    metadata = json.loads(config.BASE_DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    loaders = _create_loaders(config.BASE_DATASET_DIR, metadata["splits"], metadata["state_shape"], device)

    # Train the model.
    model = PolicyNetwork(metadata["state_shape"]).to(device)
    config.BASE_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    history = _train_model(model, loaders, config.BASE_LEARNING_RATE, config.BASE_CHECKPOINT_PATH, "Training base model")
    training_seconds = time.time() - start_time
    logging.info("Successfully saved base model to %s", config.BASE_CHECKPOINT_PATH)

    # Evaluate the best model.
    df_history = pd.DataFrame(history)
    best_record = df_history.iloc[df_history["valid_loss"].to_numpy().argmin()]
    test_metrics = _evaluate(model, loaders["test"])
    logging.info("Evaluated base model with test accuracy %.4f.", test_metrics["accuracy"])

    # Save Summary.
    config.RESULTS_MODEL_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "sample_counts": {split_name: loader.sample_count for split_name, loader in loaders.items()},
        "settings": _get_settings(config.BASE_LEARNING_RATE),
        "runtime": _get_runtime(device),
        "epoch_count": int(df_history["epoch"].max()),
        "best_epoch": int(best_record["epoch"]),
        "valid_loss": float(best_record["valid_loss"]),
        "valid_accuracy": float(best_record["valid_accuracy"]),
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "training_seconds": training_seconds,
    }
    config.BASE_TRAINING_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved base training summary to %s", config.BASE_TRAINING_SUMMARY_PATH)

    # Save Tables.
    config.RESULTS_MODEL_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Training history of each epoch.
    df_history.to_csv(config.BASE_TRAINING_HISTORY_PATH, index=False)
    logging.info("Successfully saved base training history to %s", config.BASE_TRAINING_HISTORY_PATH)

    # Test accuracy of each action.
    df_action_accuracy = pd.DataFrame(
        {
            "action_id": np.arange(config.NUM_ACTIONS),
            "test_count": test_metrics["action_counts"].astype(np.int64),
            "test_accuracy": test_metrics["action_accuracies"],
        }
    )
    df_action_accuracy.to_csv(config.BASE_TRAINING_ACTION_ACCURACY_PATH, index=False)
    logging.info("Successfully saved base training action accuracy to %s", config.BASE_TRAINING_ACTION_ACCURACY_PATH)

    # Test accuracy of each action category.
    df_category_accuracy = pd.DataFrame(
        {
            "action_category": list(config.ACTION_CATEGORY_RANGES.keys()),
            "test_count": test_metrics["category_counts"].astype(np.int64),
            "test_accuracy": test_metrics["category_accuracies"],
        }
    )
    df_category_accuracy.to_csv(config.BASE_TRAINING_CATEGORY_ACCURACY_PATH, index=False)
    logging.info("Successfully saved base training category accuracy to %s", config.BASE_TRAINING_CATEGORY_ACCURACY_PATH)


def run_finetune_training(method: str, device: torch.device) -> None:
    """Fine-tune the base model for each target persona."""
    logging.info("Starting %s fine-tuning...", method)
    torch.manual_seed(config.RANDOM_SEED)
    metadata = json.loads(config.FINETUNE_DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    df_targets = pd.read_csv(config.TARGET_PERSONAS_PATH).set_index("player_name")
    persona_ids = list(metadata["personas"].keys())
    learning_rate = config.FINETUNE_LEARNING_RATES[method]

    # Load the base model.
    logging.info("Loading base model from %s...", config.BASE_CHECKPOINT_PATH)
    model = load_policy_network(metadata["state_shape"], device)

    if method == "lora":
        model.add_lora()

    initial_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}

    stats_rows = []
    history_frames = []
    category_frames = []
    start_time = time.time()

    # Fine-tune the base model for each persona.
    for persona_index, persona_id in enumerate(persona_ids):
        loaders = _prepare_persona(model, initial_state, metadata, persona_id, device)
        base_test_metrics = _evaluate(model, loaders["test"])

        # Fine-tune the model.
        checkpoint_path = Path(str(config.FINETUNE_CHECKPOINT_PATH).format(method=method, persona_id=persona_id))
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        description = f"Fine-tuning {method} {persona_id} ({persona_index + 1}/{len(persona_ids)})"
        persona_start_time = time.time()
        history = _train_model(model, loaders, learning_rate, checkpoint_path, description)
        training_seconds = time.time() - persona_start_time

        # Evaluate the best model.
        df_history = pd.DataFrame(history)
        best_record = df_history.iloc[df_history["valid_loss"].to_numpy().argmin()]
        test_metrics = _evaluate(model, loaders["test"])
        logging.info("Fine-tuned %s with test accuracy %.4f to %.4f.", persona_id, base_test_metrics["accuracy"], test_metrics["accuracy"])

        # Record statistics, training history, and category accuracy of the persona.
        player_name = metadata["personas"][persona_id]["player_name"]
        stats_rows.append(
            {
                "persona_id": persona_id,
                "player_name": player_name,
                "selection_category": df_targets.loc[player_name, "selection_category"],
                "train_sample_count": loaders["train"].sample_count,
                "epoch_count": int(df_history["epoch"].max()),
                "best_epoch": int(best_record["epoch"]),
                "base_valid_loss": history[0]["valid_loss"],
                "base_valid_accuracy": history[0]["valid_accuracy"],
                "valid_loss": float(best_record["valid_loss"]),
                "valid_accuracy": float(best_record["valid_accuracy"]),
                "base_test_loss": base_test_metrics["loss"],
                "base_test_accuracy": base_test_metrics["accuracy"],
                "test_loss": test_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "training_seconds": training_seconds,
            }
        )
        df_history.insert(0, "persona_id", persona_id)
        history_frames.append(df_history)
        category_frames.append(
            pd.DataFrame(
                {
                    "persona_id": persona_id,
                    "action_category": list(config.ACTION_CATEGORY_RANGES.keys()),
                    "test_count": test_metrics["category_counts"].astype(np.int64),
                    "base_test_accuracy": base_test_metrics["category_accuracies"],
                    "test_accuracy": test_metrics["category_accuracies"],
                }
            )
        )

    df_stats = pd.DataFrame(stats_rows)

    # Save Summary.
    config.RESULTS_MODEL_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = Path(str(config.FINETUNE_TRAINING_SUMMARY_PATH).format(method=method))
    summary = {
        "method": method,
        "persona_count": len(df_stats),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "settings": {
            **_get_settings(learning_rate),
            **({"lora_rank": config.LORA_RANK, "lora_alpha": config.LORA_ALPHA} if method == "lora" else {}),
        },
        "runtime": _get_runtime(device),
        "mean_best_epoch": float(df_stats["best_epoch"].mean()),
        "mean_base_test_loss": float(df_stats["base_test_loss"].mean()),
        "mean_test_loss": float(df_stats["test_loss"].mean()),
        "mean_base_test_accuracy": float(df_stats["base_test_accuracy"].mean()),
        "mean_test_accuracy": float(df_stats["test_accuracy"].mean()),
        "improved_persona_count": int((df_stats["test_accuracy"] > df_stats["base_test_accuracy"]).sum()),
        "training_seconds": time.time() - start_time,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Successfully saved %s fine-tuning summary to %s", method, summary_path)

    # Save Tables.
    config.RESULTS_MODEL_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Statistics of each persona.
    stats_path = Path(str(config.FINETUNE_TRAINING_STATS_PATH).format(method=method))
    df_stats.to_csv(stats_path, index=False)
    logging.info("Successfully saved %s fine-tuning stats to %s", method, stats_path)

    # Training history of each persona and epoch.
    history_path = Path(str(config.FINETUNE_TRAINING_HISTORY_PATH).format(method=method))
    pd.concat(history_frames, ignore_index=True).to_csv(history_path, index=False)
    logging.info("Successfully saved %s fine-tuning history to %s", method, history_path)

    # Test accuracy of each persona and action category.
    category_accuracy_path = Path(str(config.FINETUNE_TRAINING_CATEGORY_ACCURACY_PATH).format(method=method))
    pd.concat(category_frames, ignore_index=True).to_csv(category_accuracy_path, index=False)
    logging.info("Successfully saved %s fine-tuning category accuracy to %s", method, category_accuracy_path)


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, choices=["base", "finetune"])
    parser.add_argument("--method", type=str, choices=list(config.FINETUNE_LEARNING_RATES.keys()))
    parser.add_argument("--device", type=str, required=True)
    args = parser.parse_args()

    if args.target == "finetune" and args.method is None:
        parser.error("--method is required for fine-tuning.")

    # Logging configuration initialization.
    utils.setup_logging()

    # Training process execution.
    if args.target == "base":
        run_base_training(torch.device(args.device))

    else:
        run_finetune_training(args.method, torch.device(args.device))
