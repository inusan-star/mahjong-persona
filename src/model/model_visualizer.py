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

    # Merge red fives into their tile types and index chi by the lowest tile.
    for row, type_ranges in enumerate(config.TILE_ACTION_RANGES.values()):
        for start, end, tile_types in type_ranges:
            tile_values[row, tile_types] += action_values[start:end]
            is_valid[row, tile_types] = True

    return np.where(is_valid, tile_values, np.nan)


def _calculate_pooled_accuracy(df: pd.DataFrame, accuracy_col: str) -> pd.Series:
    """Calculate the test accuracy of each action category over all personas."""
    correct_counts = (df[accuracy_col] * df["test_count"]).groupby(df["action_category"]).sum()

    return correct_counts / df.groupby("action_category")["test_count"].sum()


def plot_base_training_history() -> None:
    """Plot the base training history."""
    logging.info("Plotting base training history...")

    # Load history and summary.
    df = pd.read_csv(config.BASE_TRAINING_HISTORY_PATH)
    summary = json.loads(config.BASE_TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))

    # Exclude the initial model.
    df = df[df["epoch"] > 0]

    # Initialize figure with subplots.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, metric, title in [(axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")]:
        # Plot lines.
        ax.plot(df["epoch"], df[f"train_{metric}"], marker="o", label="Train")
        ax.plot(df["epoch"], df[f"valid_{metric}"], marker="s", label="Valid")

        # Plot best epoch line.
        ax.axvline(x=summary["best_epoch"], color="red", linestyle="--", label="Best Epoch")

        # Configure axes.
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()

    # Configure layout.
    fig.suptitle("Base Model Training History")
    fig.tight_layout()

    # Save plot.
    fig.savefig(config.BASE_TRAINING_HISTORY_PLOT_PATH)
    logging.info("Successfully saved base training history plot to %s", config.BASE_TRAINING_HISTORY_PLOT_PATH)
    plt.close(fig)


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


def plot_finetune_training_history() -> None:
    """Plot the fine-tuning training history."""
    logging.info("Plotting fine-tuning training history...")

    # Load history of each method.
    history_frames = {
        method: pd.read_csv(Path(str(config.FINETUNE_TRAINING_HISTORY_PATH).format(method=method))) for method in config.FINETUNE_METHODS_MAPPING
    }

    # Initialize figure with subplots.
    fig, axes = plt.subplots(2, len(history_frames), figsize=(12, 8), sharex="col", sharey="row")

    for i, (method, df) in enumerate(history_frames.items()):
        for persona_index, (_, df_persona) in enumerate(df.groupby("persona_id")):
            best_index = int(df_persona["valid_loss"].to_numpy().argmin())

            for ax, metric in [(axes[0, i], "valid_loss"), (axes[1, i], "valid_accuracy")]:
                # Plot changes from the base model.
                changes = df_persona[metric] - df_persona[metric].iloc[0]
                ax.plot(df_persona["epoch"], changes, color=f"C{i}", linewidth=1, alpha=0.3, label="Persona" if persona_index == 0 else None)

                # Plot the best epoch.
                ax.scatter(
                    df_persona["epoch"].iloc[best_index],
                    changes.iloc[best_index],
                    color=f"C{i}",
                    s=15,
                    zorder=3,
                    label="Best Epoch" if persona_index == 0 else None,
                )

        for ax in axes[:, i]:
            # Plot base model line.
            ax.axhline(y=0, color="red", linestyle="--", label="Base Model")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        # Configure axes.
        axes[0, i].set_title(config.FINETUNE_METHODS_MAPPING[method])
        axes[0, i].legend()
        axes[1, i].set_xlabel("Epoch")

    axes[0, 0].set_ylabel("Valid Loss Change")
    axes[1, 0].set_ylabel("Valid Accuracy Change")

    # Configure layout.
    fig.suptitle("Fine-tuning Training History")
    fig.tight_layout()

    # Save plot.
    fig.savefig(config.FINETUNE_TRAINING_HISTORY_PLOT_PATH)
    logging.info("Successfully saved fine-tuning training history plot to %s", config.FINETUNE_TRAINING_HISTORY_PLOT_PATH)
    plt.close(fig)


def plot_finetune_training_stats() -> None:
    """Plot the fine-tuning training statistics."""
    logging.info("Plotting fine-tuning training stats...")

    # Load statistics of each method.
    stats_frames = {
        method: pd.read_csv(Path(str(config.FINETUNE_TRAINING_STATS_PATH).format(method=method))) for method in config.FINETUNE_METHODS_MAPPING
    }
    max_best_epoch = max(int(df["best_epoch"].max()) for df in stats_frames.values())

    # Initialize figure with subplots.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot scatter.
    for method, df in stats_frames.items():
        ax1.scatter(
            df["base_test_accuracy"],
            df["test_accuracy"],
            alpha=0.7,
            edgecolors="black",
            linewidths=0.5,
            label=config.FINETUNE_METHODS_MAPPING[method],
        )

    # Plot no change line.
    limits = [min(ax1.get_xlim()[0], ax1.get_ylim()[0]), max(ax1.get_xlim()[1], ax1.get_ylim()[1])]
    ax1.plot(limits, limits, color="red", linestyle="--", linewidth=1.5, label="No Change")

    # Configure axes.
    ax1.set_xlim(limits)
    ax1.set_ylim(limits)
    ax1.set_aspect("equal")
    ax1.set_title("Test Accuracy per Persona")
    ax1.set_xlabel("Base Model")
    ax1.set_ylabel("Fine-tuned Model")
    ax1.legend()

    # Plot histogram.
    ax2.hist(
        [df["best_epoch"] for df in stats_frames.values()],
        bins=np.arange(max_best_epoch + 2) - 0.5,
        alpha=0.7,
        edgecolor="black",
        label=list(config.FINETUNE_METHODS_MAPPING.values()),
    )

    # Configure axes.
    ax2.set_title("Best Epoch per Persona")
    ax2.set_xlabel("Best Epoch")
    ax2.set_ylabel("Persona Count")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.legend()

    # Configure layout.
    fig.suptitle("Fine-tuning Training Statistics")
    fig.tight_layout()

    # Save plot.
    fig.savefig(config.FINETUNE_TRAINING_STATS_PLOT_PATH)
    logging.info("Successfully saved fine-tuning training stats plot to %s", config.FINETUNE_TRAINING_STATS_PLOT_PATH)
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
    for i, (label, accuracy) in enumerate(accuracies.items()):
        ax.bar(positions + (i - 1) * bar_width, accuracy.reindex(categories), width=bar_width, label=label)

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
    plot_base_training_history()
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
    plot_finetune_training_history()
    plot_finetune_training_stats()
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
