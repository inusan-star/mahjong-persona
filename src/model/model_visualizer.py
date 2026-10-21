import argparse
import json
import logging
from pathlib import Path

from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import src.config as config
import src.utils as utils


def _aggregate_tile_actions(action_values: np.ndarray) -> np.ndarray:
    """Aggregate values of tile actions into action types and tile types."""
    tile_values = np.zeros((len(config.TILE_ACTION_RANGES), len(config.TILE_TYPE_NAMES)))
    is_valid = np.zeros(tile_values.shape, dtype=bool)

    # Merge red fives into their tile types.
    for row, type_ranges in enumerate(config.TILE_ACTION_RANGES.values()):
        for start, end, tile_types in type_ranges:
            tile_values[row, tile_types] += action_values[start:end]
            is_valid[row, tile_types] = True

    return np.where(is_valid, tile_values, np.nan)


def _calculate_pooled_accuracy(df: pd.DataFrame, accuracy_col: str) -> pd.Series:
    """Calculate the test accuracy of each action category."""
    correct_counts = (df[accuracy_col] * df["test_count"]).groupby(df["action_category"]).sum()

    return correct_counts / df.groupby("action_category")["test_count"].sum()


def _plot_base_training_history(metric: str, title: str, plot_path: Path) -> None:
    """Plot the base training history of a metric."""
    logging.info("Plotting base training %s history...", metric)

    # Load history and summary.
    df = pd.read_csv(config.BASE_TRAINING_HISTORY_PATH)
    summary = json.loads(config.BASE_TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))

    # Exclude the initial model.
    df = df[df["epoch"] > 0]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot lines.
    ax.plot(df["epoch"], df[f"train_{metric}"], marker="o", label="Train")
    ax.plot(df["epoch"], df[f"valid_{metric}"], marker="s", label="Valid")

    # Plot best epoch line.
    ax.axvline(x=summary["best_epoch"], color="red", linestyle="--", label="Best Epoch")

    # Configure axes.
    ax.set_title(f"Base Model Training {title}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()

    # Save plot.
    fig.savefig(plot_path)
    logging.info("Successfully saved base training %s history plot to %s", metric, plot_path)
    plt.close(fig)


def _plot_finetune_training_history(metric: str, title: str, plot_path: Path) -> None:
    """Plot the fine-tuning training history of a valid metric."""
    logging.info("Plotting fine-tuning training %s history...", metric)

    # Load history of each method.
    history_frames = {
        method: pd.read_csv(Path(str(config.FINETUNE_TRAINING_HISTORY_PATH).format(method=method))) for method in config.FINETUNE_METHODS_MAPPING
    }

    # Initialize figure with subplots.
    fig, axes = plt.subplots(1, len(history_frames), figsize=(12, 4.5), sharey=True)

    for i, (method, df) in enumerate(history_frames.items()):
        ax = axes[i]

        for persona_index, (_, df_persona) in enumerate(df.groupby("persona_id")):
            # Plot changes from the base model.
            changes = df_persona[f"valid_{metric}"] - df_persona[f"valid_{metric}"].iloc[0]
            ax.plot(df_persona["epoch"], changes, color=f"C{i}", linewidth=1, alpha=0.3, label="Persona" if persona_index == 0 else None)

            # Plot the best epoch.
            best_index = int(df_persona["valid_loss"].to_numpy().argmin())
            ax.scatter(
                df_persona["epoch"].iloc[best_index],
                changes.iloc[best_index],
                color=f"C{i}",
                s=15,
                zorder=3,
                label="Best Epoch" if persona_index == 0 else None,
            )

        # Plot base model line.
        ax.axhline(y=0, color="red", linestyle="--", label="Base Model")

        # Configure axes.
        ax.set_title(config.FINETUNE_METHODS_MAPPING[method])
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()

    axes[0].set_ylabel(f"Valid {title} Change")

    # Configure layout.
    fig.suptitle(f"Fine-tuning Training {title} History")
    fig.tight_layout()

    # Save plot.
    fig.savefig(plot_path)
    logging.info("Successfully saved fine-tuning training %s history plot to %s", metric, plot_path)
    plt.close(fig)


def plot_base_training_loss_history() -> None:
    """Plot the base training loss history."""
    _plot_base_training_history("loss", "Loss", config.BASE_TRAINING_LOSS_HISTORY_PLOT_PATH)


def plot_base_training_accuracy_history() -> None:
    """Plot the base training accuracy history."""
    _plot_base_training_history("accuracy", "Accuracy", config.BASE_TRAINING_ACCURACY_HISTORY_PLOT_PATH)


def plot_base_training_action_accuracy() -> None:
    """Plot the base training action accuracy."""
    logging.info("Plotting base training action accuracy...")

    # Load statistics.
    df = pd.read_csv(config.BASE_TRAINING_ACTION_ACCURACY_PATH)

    # Calculate test accuracy of each tile action.
    test_counts = _aggregate_tile_actions(df["test_count"].to_numpy(dtype=float))
    correct_counts = _aggregate_tile_actions((df["test_accuracy"] * df["test_count"]).fillna(0).to_numpy())
    tile_accuracies = correct_counts / np.where(test_counts > 0, test_counts, np.nan)
    labels = [action_type.title() for action_type in config.TILE_ACTION_RANGES]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(14, 4))

    # Plot heatmap.
    image = ax.imshow(tile_accuracies, aspect="auto", cmap="viridis", norm=Normalize(vmin=0, vmax=1))
    fig.colorbar(image, ax=ax, label="Test Accuracy")

    # Plot boundary lines between suits and honors.
    for boundary in [8.5, 17.5, 26.5]:
        ax.axvline(x=boundary, color="white", linewidth=2)

    # Configure axes.
    ax.set_title("Base Model Test Accuracy of Tile Actions")
    ax.set_xlabel("Tile Type (Lowest Tile for Chi)")
    ax.set_ylabel("Action Type")
    ax.set_xticks(np.arange(len(config.TILE_TYPE_NAMES)))
    ax.set_xticklabels(config.TILE_TYPE_NAMES)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.grid(False)

    # Save plot.
    fig.savefig(config.BASE_TRAINING_ACTION_ACCURACY_PLOT_PATH)
    logging.info("Successfully saved base training action accuracy plot to %s", config.BASE_TRAINING_ACTION_ACCURACY_PLOT_PATH)
    plt.close(fig)


def plot_base_training_category_accuracy() -> None:
    """Plot the base training category accuracy."""
    logging.info("Plotting base training category accuracy...")

    # Load statistics.
    df = pd.read_csv(config.BASE_TRAINING_CATEGORY_ACCURACY_PATH)
    summary = json.loads(config.BASE_TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
    labels = [category.replace("abortive_draw_", "").replace("_", " ").title() for category in df["action_category"]]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(df))

    # Plot bars.
    bars = ax.bar(positions, df["test_accuracy"], width=0.6)
    ax.bar_label(bars, fmt="%.3f", fontsize=10)

    # Plot overall accuracy line.
    ax.axhline(y=summary["test_accuracy"], color="red", linestyle="--", label="Overall Accuracy")

    # Configure axes.
    ax.set_title("Base Model Test Accuracy by Action Category")
    ax.set_xlabel("Action Category")
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend(loc="upper left")

    # Save plot.
    fig.savefig(config.BASE_TRAINING_CATEGORY_ACCURACY_PLOT_PATH)
    logging.info("Successfully saved base training category accuracy plot to %s", config.BASE_TRAINING_CATEGORY_ACCURACY_PLOT_PATH)
    plt.close(fig)


def plot_finetune_training_loss_history() -> None:
    """Plot the fine-tuning training loss history."""
    _plot_finetune_training_history("loss", "Loss", config.FINETUNE_TRAINING_LOSS_HISTORY_PLOT_PATH)


def plot_finetune_training_accuracy_history() -> None:
    """Plot the fine-tuning training accuracy history."""
    _plot_finetune_training_history("accuracy", "Accuracy", config.FINETUNE_TRAINING_ACCURACY_HISTORY_PLOT_PATH)


def plot_finetune_training_accuracy_scatter() -> None:
    """Plot the fine-tuning training accuracy scatter."""
    logging.info("Plotting fine-tuning training accuracy scatter...")

    # Load statistics of each method.
    stats_frames = {
        method: pd.read_csv(Path(str(config.FINETUNE_TRAINING_STATS_PATH).format(method=method))) for method in config.FINETUNE_METHODS_MAPPING
    }

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(6.5, 6))

    # Plot scatter.
    for method, df in stats_frames.items():
        ax.scatter(
            df["base_test_accuracy"],
            df["test_accuracy"],
            alpha=0.7,
            edgecolors="black",
            linewidths=0.5,
            label=config.FINETUNE_METHODS_MAPPING[method],
        )

    # Plot no change line.
    limits = (min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1]))
    ax.plot(limits, limits, color="red", linestyle="--", linewidth=1.5, label="No Change")

    # Configure axes.
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal")
    ax.set_title("Test Accuracy per Persona")
    ax.set_xlabel("Base Model Test Accuracy")
    ax.set_ylabel("Fine-tuned Model Test Accuracy")
    ax.legend()

    # Save plot.
    fig.savefig(config.FINETUNE_TRAINING_ACCURACY_SCATTER_PLOT_PATH)
    logging.info("Successfully saved fine-tuning training accuracy scatter plot to %s", config.FINETUNE_TRAINING_ACCURACY_SCATTER_PLOT_PATH)
    plt.close(fig)


def plot_finetune_training_best_epoch() -> None:
    """Plot the fine-tuning training best epoch."""
    logging.info("Plotting fine-tuning training best epoch...")

    # Load statistics of each method.
    stats_frames = {
        method: pd.read_csv(Path(str(config.FINETUNE_TRAINING_STATS_PATH).format(method=method))) for method in config.FINETUNE_METHODS_MAPPING
    }
    max_best_epoch = max(int(df["best_epoch"].max()) for df in stats_frames.values())

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot histogram.
    ax.hist(
        [df["best_epoch"] for df in stats_frames.values()],
        bins=(np.arange(max_best_epoch + 2) - 0.5).tolist(),
        alpha=0.7,
        edgecolor="black",
        label=list(config.FINETUNE_METHODS_MAPPING.values()),
    )

    # Configure axes.
    ax.set_title("Best Epoch per Persona")
    ax.set_xlabel("Best Epoch")
    ax.set_ylabel("Persona Count")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()

    # Save plot.
    fig.savefig(config.FINETUNE_TRAINING_BEST_EPOCH_PLOT_PATH)
    logging.info("Successfully saved fine-tuning training best epoch plot to %s", config.FINETUNE_TRAINING_BEST_EPOCH_PLOT_PATH)
    plt.close(fig)


def plot_finetune_training_category_accuracy() -> None:
    """Plot the fine-tuning training category accuracy."""
    logging.info("Plotting fine-tuning training category accuracy...")

    # Load statistics of each method.
    category_frames = {
        method: pd.read_csv(Path(str(config.FINETUNE_TRAINING_CATEGORY_ACCURACY_PATH).format(method=method)))
        for method in config.FINETUNE_METHODS_MAPPING
    }
    categories = list(config.ACTION_CATEGORY_RANGES.keys())
    labels = [category.replace("abortive_draw_", "").replace("_", " ").title() for category in categories]

    # Calculate test accuracy over all personas.
    df_base = next(iter(category_frames.values()))
    accuracies = {"Base Model": _calculate_pooled_accuracy(df_base, "base_test_accuracy")}

    for method, df in category_frames.items():
        accuracies[config.FINETUNE_METHODS_MAPPING[method]] = _calculate_pooled_accuracy(df, "test_accuracy")

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(10, 5))
    bar_width = 0.25
    positions = np.arange(len(categories))

    # Plot grouped bars.
    for i, ((label, accuracy), color) in enumerate(zip(accuracies.items(), ["gray", "C0", "C1"])):
        ax.bar(positions + (i - 1) * bar_width, accuracy.reindex(categories), width=bar_width, color=color, label=label)

    # Configure axes.
    ax.set_title("Persona Test Accuracy by Action Category")
    ax.set_xlabel("Action Category")
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend(loc="upper center", ncol=3)

    # Save plot.
    fig.savefig(config.FINETUNE_TRAINING_CATEGORY_ACCURACY_PLOT_PATH)
    logging.info(
        "Successfully saved fine-tuning training category accuracy plot to %s",
        config.FINETUNE_TRAINING_CATEGORY_ACCURACY_PLOT_PATH,
    )
    plt.close(fig)


def run_base_visualizations() -> None:
    """Execute visualization generations of the base model."""
    logging.info("Starting base model visualizations generation...")

    config.RESULTS_MODEL_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Set up a consistent plot style globally.
    utils.setup_plot_style()

    # Execute each visualization generation.
    plot_base_training_loss_history()
    plot_base_training_accuracy_history()
    plot_base_training_action_accuracy()
    plot_base_training_category_accuracy()

    logging.info("Successfully generated base model visualizations.")


def run_finetune_visualizations() -> None:
    """Execute visualization generations of the fine-tuned models."""
    logging.info("Starting fine-tuned model visualizations generation...")

    config.RESULTS_MODEL_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Set up a consistent plot style globally.
    utils.setup_plot_style()

    # Execute each visualization generation.
    plot_finetune_training_loss_history()
    plot_finetune_training_accuracy_history()
    plot_finetune_training_accuracy_scatter()
    plot_finetune_training_best_epoch()
    plot_finetune_training_category_accuracy()

    logging.info("Successfully generated fine-tuned model visualizations.")


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, choices=["base", "finetune"])
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Visualizations process execution.
    if args.target == "base":
        run_base_visualizations()

    else:
        run_finetune_visualizations()
