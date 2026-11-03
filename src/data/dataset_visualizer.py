import logging

from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.config as config
import src.utils as utils


def aggregate_tile_actions(action_values: np.ndarray) -> np.ndarray:
    """Aggregate values of tile actions into action types and tile types."""
    tile_values = np.zeros((len(config.TILE_ACTION_RANGES), len(config.TILE_TYPE_NAMES)))
    is_valid = np.zeros(tile_values.shape, dtype=bool)

    # Merge red fives into their tile types.
    for row, type_ranges in enumerate(config.TILE_ACTION_RANGES.values()):
        for start, end, tile_types in type_ranges:
            tile_values[row, tile_types] += action_values[start:end]
            is_valid[row, tile_types] = True

    return np.where(is_valid, tile_values, np.nan)


def plot_base_dataset_action_distribution() -> None:
    """Plot the base dataset action distribution."""
    logging.info("Plotting base dataset action distribution...")

    # Load statistics.
    df = pd.read_csv(config.BASE_DATASET_ACTION_DISTRIBUTION_PATH)
    tile_ratios = aggregate_tile_actions(df["population_ratio"].to_numpy())
    labels = [action_type.title() for action_type in config.TILE_ACTION_RANGES]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(14, 4))

    # Plot heatmap.
    image = ax.imshow(tile_ratios, aspect="auto", cmap="viridis", norm=LogNorm())
    fig.colorbar(image, ax=ax, label="Population Ratio")

    # Plot boundary lines between suits and honors.
    for boundary in [8.5, 17.5, 26.5]:
        ax.axvline(x=boundary, color="white", linewidth=2)

    # Configure axes.
    ax.set_title("Base Dataset Tile Action Distribution")
    ax.set_xlabel("Tile Type (Lowest Tile for Chi)")
    ax.set_ylabel("Action Type")
    ax.set_xticks(np.arange(len(config.TILE_TYPE_NAMES)))
    ax.set_xticklabels(config.TILE_TYPE_NAMES)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.grid(False)

    # Save plot.
    fig.savefig(config.BASE_DATASET_ACTION_DISTRIBUTION_PLOT_PATH)
    logging.info("Successfully saved base dataset action distribution plot to %s", config.BASE_DATASET_ACTION_DISTRIBUTION_PLOT_PATH)
    plt.close(fig)


def plot_base_dataset_category_distribution() -> None:
    """Plot the base dataset category distribution."""
    logging.info("Plotting base dataset category distribution...")

    # Load statistics.
    df = pd.read_csv(config.BASE_DATASET_CATEGORY_DISTRIBUTION_PATH)
    labels = [category.replace("abortive_draw_", "").replace("_", " ").title() for category in df["action_category"]]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(10, 5))
    bar_width = 0.2
    positions = np.arange(len(df))

    # Plot grouped bars.
    for i, split_name in enumerate(["population", "train", "valid", "test"]):
        ax.bar(positions + (i - 1.5) * bar_width, df[f"{split_name}_ratio"], width=bar_width, label=split_name.title())

    # Configure axes.
    ax.set_title("Base Dataset Action Category Distribution")
    ax.set_xlabel("Action Category")
    ax.set_ylabel("Ratio")
    ax.set_yscale("log")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend(ncol=4)

    # Save plot.
    fig.savefig(config.BASE_DATASET_CATEGORY_DISTRIBUTION_PLOT_PATH)
    logging.info("Successfully saved base dataset category distribution plot to %s", config.BASE_DATASET_CATEGORY_DISTRIBUTION_PLOT_PATH)
    plt.close(fig)


def plot_finetune_dataset_category_distribution() -> None:
    """Plot the fine-tuning dataset category distribution."""
    logging.info("Plotting fine-tuning dataset category distribution...")

    # Load statistics.
    df = pd.read_csv(config.FINETUNE_DATASET_CATEGORY_DISTRIBUTION_PATH)
    df_base = pd.read_csv(config.BASE_DATASET_CATEGORY_DISTRIBUTION_PATH)
    categories = df_base["action_category"].tolist()
    labels = [category.replace("abortive_draw_", "").replace("_", " ").title() for category in categories]
    persona_ratios = [df[df["action_category"] == category]["all_ratio"] / ratio for category, ratio in zip(categories, df_base["population_ratio"])]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(categories))

    # Plot box plot.
    ax.boxplot(
        persona_ratios,
        positions=positions,
        widths=0.5,
        tick_labels=labels,
        patch_artist=True,
        boxprops={"facecolor": "C0", "alpha": 0.7},
        medianprops={"color": "black"},
    )

    # Plot population line.
    ax.axhline(y=1.0, color="magenta", linestyle="--", label="Base Population")

    # Configure axes.
    ax.set_title("Persona Action Category Distribution")
    ax.set_xlabel("Action Category")
    ax.set_ylabel("Ratio to Base Population")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend()

    # Save plot.
    fig.savefig(config.FINETUNE_DATASET_CATEGORY_DISTRIBUTION_PLOT_PATH)
    logging.info(
        "Successfully saved fine-tuning dataset category distribution plot to %s",
        config.FINETUNE_DATASET_CATEGORY_DISTRIBUTION_PLOT_PATH,
    )
    plt.close(fig)


def plot_finetune_dataset_sample_count() -> None:
    """Plot the fine-tuning dataset sample count."""
    logging.info("Plotting fine-tuning dataset sample count...")

    # Load statistics.
    df = pd.read_csv(config.FINETUNE_DATASET_STATS_PATH)

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot histogram.
    ax.hist(df["train_sample_count"] / 1000, bins=15, alpha=0.7, edgecolor="black")

    # Configure axes.
    ax.set_title("Train Samples per Persona")
    ax.set_xlabel("Train Sample Count (Thousands)")
    ax.set_ylabel("Persona Count")

    # Save plot.
    fig.savefig(config.FINETUNE_DATASET_SAMPLE_COUNT_PLOT_PATH)
    logging.info("Successfully saved fine-tuning dataset sample count plot to %s", config.FINETUNE_DATASET_SAMPLE_COUNT_PLOT_PATH)
    plt.close(fig)


def plot_finetune_dataset_deviation() -> None:
    """Plot the fine-tuning dataset deviation."""
    logging.info("Plotting fine-tuning dataset deviation...")

    # Load statistics.
    df = pd.read_csv(config.FINETUNE_DATASET_STATS_PATH)
    comparison_names = ["sampled_vs_all", "valid_vs_train", "test_vs_train"]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot box plot.
    ax.boxplot(
        [df[f"{comparison_name}_total_variation_distance"] for comparison_name in comparison_names],
        tick_labels=["Sampled vs. All Games", "Valid vs. Train", "Test vs. Train"],
        widths=0.5,
        patch_artist=True,
        boxprops={"facecolor": "C0", "alpha": 0.7},
        medianprops={"color": "black"},
    )

    # Configure axes.
    ax.set_title("Action Distribution Deviation")
    ax.set_ylabel("Total Variation Distance")

    # Save plot.
    fig.savefig(config.FINETUNE_DATASET_DEVIATION_PLOT_PATH)
    logging.info("Successfully saved fine-tuning dataset deviation plot to %s", config.FINETUNE_DATASET_DEVIATION_PLOT_PATH)
    plt.close(fig)


def run_visualizations() -> None:
    """Execute all visualization generations."""
    logging.info("Starting visualizations generation...")

    config.RESULTS_DATA_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Set up a consistent plot style globally.
    utils.setup_plot_style()

    # Execute each visualization generation.
    plot_base_dataset_action_distribution()
    plot_base_dataset_category_distribution()
    plot_finetune_dataset_category_distribution()
    plot_finetune_dataset_sample_count()
    plot_finetune_dataset_deviation()

    logging.info("Successfully generated all visualizations.")


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Visualizations process execution.
    run_visualizations()
