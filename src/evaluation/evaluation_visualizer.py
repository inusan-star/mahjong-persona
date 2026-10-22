import argparse
import json
import logging
from pathlib import Path
from typing import Any

from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.config as config
import src.utils as utils


def _plot_imitation_cross_persona_perplexity(method: str) -> None:
    """Plot the imitation cross-persona perplexity of a method."""
    logging.info("Plotting %s imitation cross-persona perplexity...", method)

    # Load statistics.
    df = pd.read_csv(config.IMITATION_CROSS_PERSONA_PERPLEXITY_PATH)
    df_stats = pd.read_csv(config.IMITATION_PERSONA_STATS_PATH)
    groups = df_stats["selection_category"].str.split("_").str[0]
    group_names = ["pure", "hybrid", "random"]

    # Order personas by selection groups.
    df_stats = df_stats.assign(group=groups.map({name: i for i, name in enumerate(group_names)})).sort_values(
        ["group", "selection_category", "persona_id"]
    )
    persona_ids = df_stats["persona_id"].tolist()
    df_method = df[df["model_method"] == method]
    matrix = df_method.pivot(index="model_persona_id", columns="persona_id", values="perplexity").loc[persona_ids, persona_ids].to_numpy()

    # Divide by the geometric mean of each test persona.
    relative_matrix = matrix / np.exp(np.log(matrix).mean(axis=0))
    max_ratio = max(relative_matrix.max(), 1 / relative_matrix.min())

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(7, 6))

    # Plot heatmap.
    image = ax.imshow(relative_matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=1.0, vmin=1 / max_ratio, vmax=max_ratio))
    fig.colorbar(image, ax=ax, label="Relative Perplexity")

    # Plot boundary lines between selection groups.
    group_counts = df_stats["group"].value_counts().sort_index().to_numpy()

    for boundary in np.cumsum(group_counts)[:-1] - 0.5:
        ax.axhline(y=boundary, color="black", linewidth=1)
        ax.axvline(x=boundary, color="black", linewidth=1)

    # Configure axes.
    centers = np.cumsum(group_counts) - group_counts / 2 - 0.5
    ax.set_title(f"Cross-persona Test Perplexity ({config.FINETUNE_METHODS_MAPPING[method]})")
    ax.set_xlabel("Test Persona")
    ax.set_ylabel("Model Persona")
    ax.set_xticks(centers)
    ax.set_xticklabels([name.title() for name in group_names])
    ax.set_yticks(centers)
    ax.set_yticklabels([name.title() for name in group_names], rotation=90, va="center")
    ax.grid(False)

    # Save plot.
    plot_path = Path(str(config.IMITATION_CROSS_PERSONA_PERPLEXITY_PLOT_PATH).format(method=method))
    fig.savefig(plot_path)
    logging.info("Successfully saved %s imitation cross-persona perplexity plot to %s", method, plot_path)
    plt.close(fig)


def plot_imitation_full_cross_persona_perplexity() -> None:
    """Plot the imitation cross-persona perplexity of full fine-tuning."""
    _plot_imitation_cross_persona_perplexity("full")


def plot_imitation_lora_cross_persona_perplexity() -> None:
    """Plot the imitation cross-persona perplexity of LoRA."""
    _plot_imitation_cross_persona_perplexity("lora")


def plot_imitation_model_comparison() -> None:
    """Plot the imitation model comparison."""
    logging.info("Plotting imitation model comparison...")

    # Load statistics.
    df = pd.read_csv(config.IMITATION_MODEL_COMPARISON_PATH)
    df_first = df[df["method"] == next(iter(config.FINETUNE_METHODS_MAPPING))]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))
    box_width = 0.3
    box_style: dict[str, Any] = {"patch_artist": True, "widths": box_width * 0.8, "medianprops": {"color": "black"}}

    # Plot base model box.
    box = ax.boxplot([df_first["base_perplexity"]], positions=[0], **box_style)
    box["boxes"][0].set(facecolor="gray", alpha=0.7, label="Base Model")

    # Plot other and own model boxes.
    for i, (method, label) in enumerate(config.FINETUNE_METHODS_MAPPING.items()):
        df_method = df[df["method"] == method]
        box = ax.boxplot(
            [df_method["other_perplexity"], df_method["own_perplexity"]], positions=np.array([1, 2]) + (i - 0.5) * box_width, **box_style
        )

        for patch in box["boxes"]:
            patch.set(facecolor=f"C{i}", alpha=0.7)

        box["boxes"][0].set_label(label)

    # Configure axes.
    ax.set_title("Test Perplexity per Persona")
    ax.set_xlabel("Model")
    ax.set_ylabel("Test Perplexity")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Base Model", "Other Persona Models", "Own Persona Model"])
    ax.legend()

    # Save plot.
    fig.savefig(config.IMITATION_MODEL_COMPARISON_PLOT_PATH)
    logging.info("Successfully saved imitation model comparison plot to %s", config.IMITATION_MODEL_COMPARISON_PLOT_PATH)
    plt.close(fig)


def plot_imitation_stylometry_accuracy() -> None:
    """Plot the imitation stylometry accuracy."""
    logging.info("Plotting imitation stylometry accuracy...")

    # Load statistics and summary.
    df = pd.read_csv(config.IMITATION_STYLOMETRY_ACCURACY_PATH)
    summary = json.loads(config.IMITATION_SUMMARY_PATH.read_text(encoding="utf-8"))

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot lines.
    for (method, label), marker, linestyle in zip(config.FINETUNE_METHODS_MAPPING.items(), ["o", "s"], ["-", "--"]):
        df_method = df[df["method"] == method]
        ax.plot(df_method["game_count"], df_method["accuracy"], marker=marker, linestyle=linestyle, label=label)

    # Plot chance line.
    chance_accuracy = summary["stylometry_chance_accuracy"]
    ax.axhline(y=chance_accuracy, color="red", linestyle=":", label=f"Chance ({chance_accuracy:.0%})")

    # Configure axes.
    ax.set_title("Stylometry Accuracy")
    ax.set_xlabel("Number of Games")
    ax.set_ylabel("Accuracy")
    ax.set_xscale("log")
    ax.set_xticks(config.STYLOMETRY_GAME_COUNTS)
    ax.set_xticklabels([str(game_count) for game_count in config.STYLOMETRY_GAME_COUNTS])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right")

    # Save plot.
    fig.savefig(config.IMITATION_STYLOMETRY_ACCURACY_PLOT_PATH)
    logging.info("Successfully saved imitation stylometry accuracy plot to %s", config.IMITATION_STYLOMETRY_ACCURACY_PLOT_PATH)
    plt.close(fig)


def run_imitation_visualizations() -> None:
    """Execute visualization generations of the action imitation."""
    logging.info("Starting imitation visualizations generation...")

    config.RESULTS_IMITATION_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Set up a consistent plot style globally.
    utils.setup_plot_style()

    # Execute each visualization generation.
    plot_imitation_full_cross_persona_perplexity()
    plot_imitation_lora_cross_persona_perplexity()
    plot_imitation_model_comparison()
    plot_imitation_stylometry_accuracy()

    logging.info("Successfully generated imitation visualizations.")


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, choices=["imitation"])
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Visualizations process execution.
    run_imitation_visualizations()
