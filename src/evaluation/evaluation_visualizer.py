import argparse
import io
import json
import logging
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any, cast
import xml.etree.ElementTree as ET

import cairocffi
from cairosvg.surface import PDFSurface
from matplotlib.colors import TwoSlopeNorm
from matplotlib.projections.polar import PolarAxes
import matplotlib.pyplot as plt
from mjx import Observation
import mjx.visualizer
from mjx.visualizer.svg import to_svg
import numpy as np
import pandas as pd

from src.analysis.analysis_visualizer import draw_gmm_ellipse, normalize_process_metrics, set_radar_range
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

    # Plot lines with confidence intervals.
    for (method, label), marker, linestyle in zip(config.FINETUNE_METHODS_MAPPING.items(), ["o", "s"], ["-", "--"]):
        df_method = df[df["method"] == method]
        errors = [df_method["accuracy"] - df_method["ci_lower"], df_method["ci_upper"] - df_method["accuracy"]]
        ax.errorbar(df_method["game_count"], df_method["accuracy"], yerr=errors, marker=marker, linestyle=linestyle, capsize=4, label=label)

    # Plot chance line.
    chance_accuracy = summary["stylometry_chance_accuracy"]
    ax.axhline(y=chance_accuracy, color="magenta", linestyle=":", label=f"Chance ({chance_accuracy:.0%})")

    # Configure axes.
    ax.set_title("Stylometry Accuracy")
    ax.set_xlabel("Number of Games")
    ax.set_ylabel("Accuracy")
    ax.set_xscale("log")
    ax.set_xticks(config.STYLOMETRY_GAME_COUNTS)
    ax.set_xticklabels([str(game_count) for game_count in config.STYLOMETRY_GAME_COUNTS])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)

    # Place the chance line after the methods in the legend.
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="center right")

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


def _plot_reproduction_metric_scatter(match: str, method: str) -> None:
    """Plot the reproduction metric scatter of a match and method."""
    logging.info("Plotting %s %s reproduction metric scatter...", match, method)

    # Load metrics and statistics.
    df_human = pd.read_csv(config.REPRODUCTION_HUMAN_METRICS_PATH).set_index("persona_id").drop("population")
    df_agents = pd.read_csv(config.REPRODUCTION_AGENT_METRICS_PATH)
    df_stats = pd.read_csv(config.REPRODUCTION_METRIC_STATS_PATH)
    df_condition = df_agents[(df_agents["match"] == match) & (df_agents["method"] == method)].set_index("persona_id").loc[df_human.index]
    df_stats = df_stats[(df_stats["match"] == match) & (df_stats["method"] == method)].set_index("metric")

    # Initialize figure.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))

    for ax, (metric, label) in zip(axes.flat, config.PROCESS_METRICS_MAPPING.items()):
        # Plot scatter.
        ax.scatter(df_human[metric], df_condition[metric], s=25, alpha=0.7)

        # Plot identity line.
        lower = min(df_human[metric].min(), df_condition[metric].min())
        upper = max(df_human[metric].max(), df_condition[metric].max())
        margin = (upper - lower) * 0.05
        ax.plot([lower - margin, upper + margin], [lower - margin, upper + margin], color="black", linestyle="--", linewidth=1.5)

        # Configure axes.
        ax.set_title(label)
        ax.set_xlabel("Persona")
        ax.set_ylabel("Agent")
        ax.set_xlim(lower - margin, upper + margin)
        ax.set_ylim(lower - margin, upper + margin)
        ax.text(
            0.05,
            0.95,
            rf"$\rho$ = {df_stats.loc[metric, 'spearman_correlation']:.2f}" + f"\nNoise Ceiling = {df_stats.loc[metric, 'noise_ceiling']:.2f}",
            transform=ax.transAxes,
            va="top",
        )

    fig.suptitle(f"Process Metrics of Personas and Agents ({config.MATCH_TARGETS_MAPPING[match]}, {config.FINETUNE_METHODS_MAPPING[method]})")

    # Save plot.
    plot_path = Path(str(config.REPRODUCTION_METRIC_SCATTER_PLOT_PATH).format(match=match, method=method))
    fig.savefig(plot_path)
    logging.info("Successfully saved %s %s reproduction metric scatter plot to %s", match, method, plot_path)
    plt.close(fig)


def _plot_reproduction_style_space(match: str, method: str) -> None:
    """Plot the reproduction style space of a match and method."""
    logging.info("Plotting %s %s reproduction style space...", match, method)

    # Load positions and model.
    df_human = pd.read_csv(config.REPRODUCTION_HUMAN_METRICS_PATH).set_index("persona_id")
    df_agents = pd.read_csv(config.REPRODUCTION_AGENT_METRICS_PATH)
    df_condition = df_agents[(df_agents["match"] == match) & (df_agents["method"] == method)].set_index("persona_id")
    df_personas = df_human.drop("population")
    groups = df_personas["selection_category"].str.split("_").str[0]
    human_positions = df_personas[["pc_1", "pc_2"]].to_numpy()
    agent_positions = df_condition.loc[df_personas.index, ["pc_1", "pc_2"]].to_numpy()

    with open(config.GMM_MODEL_PATH, "rb") as model_file:
        gmm = pickle.load(model_file)

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(9, 7.5))
    cmap = plt.get_cmap("tab10")

    # Plot zero axes.
    ax.axhline(y=0, color="black", linestyle="--", linewidth=1.0, alpha=0.4, zorder=1)
    ax.axvline(x=0, color="black", linestyle="--", linewidth=1.0, alpha=0.4, zorder=1)

    # Plot cluster ellipses.
    for cluster_id in range(gmm.n_components):
        draw_gmm_ellipse(
            center_coords=gmm.means_[cluster_id],
            covariance_matrix=gmm.covariances_[cluster_id],
            ax=ax,
            edgecolor=cmap(cluster_id),
            facecolor="none",
            linestyle="--",
            alpha=0.8,
            linewidth=2,
            zorder=1,
        )

    # Plot arrows from personas to agents.
    ax.quiver(
        human_positions[:, 0],
        human_positions[:, 1],
        agent_positions[:, 0] - human_positions[:, 0],
        agent_positions[:, 1] - human_positions[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color="gray",
        width=0.003,
        zorder=2,
    )

    # Plot personas with the markers of the target personas plot.
    for cluster_id in range(gmm.n_components):
        mask = ((groups == "pure") & (df_personas["cluster_id"] == cluster_id)).to_numpy()
        ax.scatter(
            *human_positions[mask].T,
            s=50,
            facecolors="none",
            edgecolors=cmap(cluster_id),
            linewidths=2,
            label=f"Selected Pure (Cluster {cluster_id})",
            zorder=3,
        )

    for i, (group, marker) in enumerate([("hybrid", "^"), ("random", "s")]):
        mask = (groups == group).to_numpy()
        ax.scatter(
            *human_positions[mask].T,
            s=50,
            color=cmap(gmm.n_components + i),
            marker=marker,
            edgecolors="black",
            linewidths=0.5,
            label=f"Selected {group.title()}",
            zorder=3,
        )

    # Plot agents.
    ax.scatter(*agent_positions.T, s=12, color="black", label="Fine-tuned Agent", zorder=4)

    # Plot base population and base agent.
    ax.scatter(*df_human.loc["population", ["pc_1", "pc_2"]], s=300, color="black", marker="*", label="Base Population", zorder=5)
    ax.scatter(*df_condition.loc["base", ["pc_1", "pc_2"]], s=120, marker="D", facecolors="white", edgecolors="black", label="Base Agent", zorder=5)

    # Configure axes.
    ax.set_title(f"Personas and Agents in PCA Space ({config.MATCH_TARGETS_MAPPING[match]}, {config.FINETUNE_METHODS_MAPPING[method]})")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=11)

    # Save plot.
    plot_path = Path(str(config.REPRODUCTION_STYLE_SPACE_PLOT_PATH).format(match=match, method=method))
    fig.savefig(plot_path)
    logging.info("Successfully saved %s %s reproduction style space plot to %s", match, method, plot_path)
    plt.close(fig)


def plot_reproduction_spread_ratio() -> None:
    """Plot the reproduction spread ratio."""
    logging.info("Plotting reproduction spread ratio...")

    # Load statistics.
    df = pd.read_csv(config.REPRODUCTION_METRIC_STATS_PATH)
    metrics = config.PROCESS_METRICS_COLS + ["pc_1", "pc_2"]
    labels = list(config.PROCESS_METRICS_MAPPING.values()) + ["Principal Component 1", "Principal Component 2"]
    conditions = [(match, method) for match in config.MATCH_TARGETS_MAPPING for method in config.FINETUNE_METHODS_MAPPING]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(9, 7))

    # Plot ratios with confidence intervals.
    for i, ((match, method), marker) in enumerate(zip(conditions, ["o", "s", "^", "D"])):
        df_condition = df[(df["match"] == match) & (df["method"] == method)].set_index("metric").loc[metrics]
        errors = [df_condition["spread_ratio"] - df_condition["ci_lower"], df_condition["ci_upper"] - df_condition["spread_ratio"]]
        positions = np.arange(len(metrics)) + (i - 1.5) * 0.18
        ax.errorbar(
            df_condition["spread_ratio"],
            positions,
            xerr=errors,
            fmt=marker,
            capsize=4,
            label=f"{config.MATCH_TARGETS_MAPPING[match]}, {config.FINETUNE_METHODS_MAPPING[method]}",
        )

    # Plot equal spread line.
    ax.axvline(x=1.0, color="black", linestyle="--", linewidth=1.5)

    # Configure axes.
    ax.set_title("Spread Ratio of Agents to Personas")
    ax.set_xlabel("Spread Ratio (Agent SD / Persona SD)")
    ax.set_yticks(np.arange(len(metrics)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    # Save plot.
    fig.savefig(config.REPRODUCTION_SPREAD_RATIO_PLOT_PATH)
    logging.info("Successfully saved reproduction spread ratio plot to %s", config.REPRODUCTION_SPREAD_RATIO_PLOT_PATH)
    plt.close(fig)


def plot_reproduction_style_distance() -> None:
    """Plot the reproduction style distance."""
    logging.info("Plotting reproduction style distance...")

    # Load distances and noise floors.
    df = pd.read_csv(config.REPRODUCTION_STYLE_DISTANCE_PATH)
    comparisons = json.loads(config.REPRODUCTION_SUMMARY_PATH.read_text(encoding="utf-8"))["distance_comparisons"]
    conditions = [(match, method) for match in config.MATCH_TARGETS_MAPPING for method in config.FINETUNE_METHODS_MAPPING]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    box_style: dict[str, Any] = {"patch_artist": True, "widths": 0.7, "medianprops": {"color": "black"}}

    # Plot base and fine-tuned agent boxes.
    for i, (match, method) in enumerate(conditions):
        df_condition = df[(df["match"] == match) & (df["method"] == method)]
        box = ax.boxplot([df_condition["base_distance"], df_condition["agent_distance"]], positions=[i * 3, i * 3 + 1], **box_style)
        box["boxes"][0].set(facecolor="gray", alpha=0.7, label="Base Agent" if i == 0 else None)
        box["boxes"][1].set(facecolor="C0", alpha=0.7, label="Fine-tuned Agent" if i == 0 else None)
        ax.hlines(
            comparisons[f"{match}_{method}"]["noise_floor"],
            i * 3 - 0.5,
            i * 3 + 1.5,
            color="magenta",
            linestyle="--",
            linewidth=1.5,
            label="Noise Floor" if i == 0 else "_nolegend_",
        )

    # Configure axes.
    ax.set_title("PCA Space Distance to Personas")
    ax.set_ylabel("Distance to Persona")
    ax.set_xticks([i * 3 + 0.5 for i in range(len(conditions))])
    ax.set_xticklabels([f"{config.MATCH_TARGETS_MAPPING[match]}\n{config.FINETUNE_METHODS_MAPPING[method]}" for match, method in conditions])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    # Save plot.
    fig.savefig(config.REPRODUCTION_STYLE_DISTANCE_PLOT_PATH)
    logging.info("Successfully saved reproduction style distance plot to %s", config.REPRODUCTION_STYLE_DISTANCE_PLOT_PATH)
    plt.close(fig)


def plot_reproduction_cluster_agreement() -> None:
    """Plot the reproduction cluster agreement."""
    logging.info("Plotting reproduction cluster agreement...")

    # Load statistics.
    df = pd.read_csv(config.REPRODUCTION_CLUSTER_AGREEMENT_PATH)
    groups = ["all", "pure", "hybrid", "random"]
    conditions = [(match, method) for match in config.MATCH_TARGETS_MAPPING for method in config.FINETUNE_METHODS_MAPPING]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bar_width = 0.2

    # Plot agreement bars and base agent agreement.
    for i, (match, method) in enumerate(conditions):
        df_condition = df[(df["match"] == match) & (df["method"] == method)].set_index("selection_group").loc[groups]
        errors = [df_condition["agreement"] - df_condition["ci_lower"], df_condition["ci_upper"] - df_condition["agreement"]]
        positions = np.arange(len(groups)) + (i - 1.5) * bar_width
        ax.bar(
            positions,
            df_condition["agreement"],
            bar_width,
            yerr=errors,
            capsize=4,
            alpha=0.8,
            label=f"{config.MATCH_TARGETS_MAPPING[match]}, {config.FINETUNE_METHODS_MAPPING[method]}",
        )
        ax.scatter(
            positions,
            df_condition["base_agreement"],
            s=60,
            marker="D",
            facecolors="white",
            edgecolors="black",
            label="Base Agent" if i == 0 else None,
            zorder=3,
        )

    # Configure axes.
    ax.set_title("Cluster Agreement with Personas")
    ax.set_xlabel("Selection Group")
    ax.set_ylabel("Cluster Agreement")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([group.title() for group in groups])
    ax.set_ylim(0, 1.05)

    # Place the base agent after the conditions in the legend.
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    # Save plot.
    fig.savefig(config.REPRODUCTION_CLUSTER_AGREEMENT_PLOT_PATH)
    logging.info("Successfully saved reproduction cluster agreement plot to %s", config.REPRODUCTION_CLUSTER_AGREEMENT_PLOT_PATH)
    plt.close(fig)


def run_reproduction_visualizations() -> None:
    """Execute visualization generations of the play style reproduction."""
    logging.info("Starting reproduction visualizations generation...")

    config.RESULTS_REPRODUCTION_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Set up a consistent plot style globally.
    utils.setup_plot_style()

    # Execute each visualization generation.
    for match in config.MATCH_TARGETS_MAPPING:
        for method in config.FINETUNE_METHODS_MAPPING:
            _plot_reproduction_metric_scatter(match, method)
            _plot_reproduction_style_space(match, method)

    plot_reproduction_spread_ratio()
    plot_reproduction_style_distance()
    plot_reproduction_cluster_agreement()

    logging.info("Successfully generated reproduction visualizations.")


def _plot_skill_strength_scatter(match: str, method: str) -> None:
    """Plot the skill strength scatter of a match and method."""
    logging.info("Plotting %s %s skill strength scatter...", match, method)

    # Load strength and statistics.
    df_human = pd.read_csv(config.SKILL_HUMAN_STRENGTH_PATH).set_index("persona_id")
    df_agents = pd.read_csv(config.SKILL_AGENT_STRENGTH_PATH)
    df_stats = pd.read_csv(config.SKILL_STRENGTH_STATS_PATH)
    df_condition = df_agents[(df_agents["match"] == match) & (df_agents["method"] == method)].set_index("persona_id")
    df_persona_agents = df_condition.loc[df_human.index]
    df_stats = df_stats[(df_stats["match"] == match) & (df_stats["method"] == method)].set_index("metric")

    # Initialize figure.
    fig, axes = plt.subplots(1, len(config.STRENGTH_METRICS_MAPPING), figsize=(10, 5))

    for ax, (metric, label) in zip(axes.flat, config.STRENGTH_METRICS_MAPPING.items()):
        base_value = df_condition.loc["base", metric]

        # Plot scatter.
        ax.scatter(df_human[metric], df_persona_agents[metric], s=25, alpha=0.7)

        # Plot identity line and base agent line.
        lower = min(df_human[metric].min(), df_persona_agents[metric].min(), base_value)
        upper = max(df_human[metric].max(), df_persona_agents[metric].max(), base_value)
        margin = (upper - lower) * 0.05
        ax.plot([lower - margin, upper + margin], [lower - margin, upper + margin], color="black", linestyle="--", linewidth=1.5)
        ax.axhline(y=base_value, color="magenta", linestyle=":", linewidth=2, label="Base Agent")

        # Configure axes.
        ax.set_title(label)
        ax.set_xlabel("Persona")
        ax.set_ylabel("Agent")
        ax.set_xlim(lower - margin, upper + margin)
        ax.set_ylim(lower - margin, upper + margin)
        ax.text(
            0.05,
            0.95,
            rf"$\rho$ = {df_stats.loc[metric, 'spearman_correlation']:.2f}" + f"\nNoise Ceiling = {df_stats.loc[metric, 'noise_ceiling']:.2f}",
            transform=ax.transAxes,
            va="top",
        )

    fig.suptitle(f"Strength of Personas and Agents ({config.MATCH_TARGETS_MAPPING[match]}, {config.FINETUNE_METHODS_MAPPING[method]})")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0))

    # Save plot.
    plot_path = Path(str(config.SKILL_STRENGTH_SCATTER_PLOT_PATH).format(match=match, method=method))
    fig.savefig(plot_path)
    logging.info("Successfully saved %s %s skill strength scatter plot to %s", match, method, plot_path)
    plt.close(fig)


def run_skill_visualizations() -> None:
    """Execute visualization generations of the strength transfer."""
    logging.info("Starting skill visualizations generation...")

    config.RESULTS_SKILL_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Set up a consistent plot style globally.
    utils.setup_plot_style()

    # Execute each visualization generation.
    for match in config.MATCH_TARGETS_MAPPING:
        for method in config.FINETUNE_METHODS_MAPPING:
            _plot_skill_strength_scatter(match, method)

    logging.info("Successfully generated skill visualizations.")


def _format_action(action_id: int) -> str:
    """Format an action ID as the action name with its tiles."""
    category = next(name for name, (start, end) in config.ACTION_CATEGORY_RANGES.items() if start <= action_id < end)
    label = category.replace("abortive_draw_", "").replace("_", " ").title()

    # Append the tiles, where the second range has a red five.
    for range_index, (start, end, tile_types) in enumerate(config.TILE_ACTION_RANGES.get(category, [])):
        if start <= action_id < end:
            tile_type = tile_types[action_id - start]
            tile_count = 3 if category == "chi" else 1
            label += " " + "-".join(config.TILE_TYPE_NAMES[tile_type + offset] for offset in range(tile_count))
            label += " (Red)" if range_index == 1 else ""

    return label


class _FixedDatePDFSurface(PDFSurface):
    """PDF surface with a fixed creation date."""

    def _create_surface(self, width: float, height: float) -> tuple:
        surface, width, height = super()._create_surface(width, height)
        surface.set_metadata(cairocffi.PDF_METADATA_CREATE_DATE, "1970-01-01T00:00:00Z")

        return surface, width, height


def _write_board_font_config() -> str:
    """Write a font configuration for the boards."""
    font_dir = Path(cast(str, mjx.visualizer.__file__)).parent
    font_config = (
        f"<fontconfig><include>/etc/fonts/fonts.conf</include><dir>{font_dir}</dir>"
        '<match><test name="family"><string>serif</string></test>'
        '<edit name="family" binding="strong"><string>Noto Serif CJK JP</string></edit></match></fontconfig>'
    )

    with tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False) as file:
        file.write(font_config)

    return file.name


def _place_svgs_side_by_side(left_svg: str, right_svg: str) -> str:
    """Place two SVG images side by side at the height of the left one."""
    namespace = "http://www.w3.org/2000/svg"
    ET.register_namespace("", namespace)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    left, right = ET.fromstring(left_svg), ET.fromstring(right_svg)
    left_width, height = float(left.attrib["width"]), float(left.attrib["height"])
    _, _, view_width, view_height = map(float, right.attrib["viewBox"].split())
    right_width = height * view_width / view_height
    right.attrib.update({"x": str(left_width), "width": str(right_width), "height": str(height)})

    root = ET.Element(f"{{{namespace}}}svg", {"version": "1.1", "width": str(left_width + right_width), "height": str(height)})
    root.extend([left, right])

    return ET.tostring(root, encoding="unicode")


def _plot_case_decision_difference(persona_id: str) -> None:
    """Plot the board and action probabilities of the selected decision of a representative."""
    logging.info("Plotting %s case decision difference...", persona_id)

    # Load summary and probabilities.
    summary = json.loads(config.CASE_SUMMARY_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(config.CASE_DECISION_DIFFERENCE_PATH)
    decision = summary["decision_differences"][persona_id]
    df_probabilities = df[df["persona_id"] == persona_id].pivot(index="action_id", columns="model_persona_id", values="probability")
    model_persona_ids = list(summary["representatives"]) + ["base"]
    positions = np.arange(len(df_probabilities))
    bar_height = 0.8 / len(model_persona_ids)
    cmap = plt.get_cmap("tab10")

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(7, 8))

    # Plot bars of the representative models and the base model.
    for i, model_persona_id in enumerate(model_persona_ids):
        if model_persona_id == "base":
            color, label = "gray", "Base Model"

        else:
            cluster_id = summary["representatives"][model_persona_id]["cluster_id"]
            color, label = cmap(cluster_id), f"Cluster {cluster_id} Representative"

        offsets = (i - (len(model_persona_ids) - 1) / 2) * bar_height
        ax.barh(positions + offsets, df_probabilities[model_persona_id], height=bar_height, color=color, label=label)

    # Configure axes.
    cluster_id = summary["representatives"][persona_id]["cluster_id"]
    ax.set_title(f"Largest Own-model Margin: Cluster {cluster_id} Representative")
    ax.set_xlabel("Probability")
    ax.set_xlim(0, 1)
    ax.set_yticks(positions)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

    # Mark the actual action of the representative in bold.
    is_actual = df_probabilities.index == decision["action_id"]
    labels = [_format_action(action_id) for action_id in df_probabilities.index]
    ax.set_yticklabels([f"{label} (Actual)" if actual else label for label, actual in zip(labels, is_actual)])
    ax.get_yticklabels()[int(np.argmax(is_actual))].set_fontweight("bold")

    # Save the board and the probabilities side by side.
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None})
    plt.close(fig)

    # Cast the board SVG because mjx annotates its return type as None.
    board_svg = cast(str, to_svg(Observation(json.dumps(decision["observation"])).to_proto()))
    plot_path = Path(str(config.CASE_DECISION_DIFFERENCE_PLOT_PATH).format(persona_id=persona_id))
    _FixedDatePDFSurface.convert(bytestring=_place_svgs_side_by_side(board_svg, buffer.getvalue()).encode("utf-8"), write_to=str(plot_path))
    logging.info("Successfully saved %s case decision difference plot to %s", persona_id, plot_path)


def _plot_case_style_radar(persona_id: str) -> None:
    """Plot the process metrics of a representative, its fine-tuned agent, and the base agent."""
    logging.info("Plotting %s case style radar...", persona_id)

    # Load metrics of the primary match and method.
    summary = json.loads(config.CASE_SUMMARY_PATH.read_text(encoding="utf-8"))
    df_human = pd.read_csv(config.REPRODUCTION_HUMAN_METRICS_PATH).set_index("persona_id")
    df_agents = pd.read_csv(config.REPRODUCTION_AGENT_METRICS_PATH)
    df_condition = df_agents[(df_agents["match"] == "base_opponent") & (df_agents["method"] == next(iter(config.FINETUNE_METHODS_MAPPING)))]
    df_condition = df_condition.set_index("persona_id")
    metrics = config.PROCESS_METRICS_COLS
    cluster_id = summary["representatives"][persona_id]["cluster_id"]
    color = plt.get_cmap("tab10")(cluster_id)

    # Normalize metrics of all representatives to share the radial range.
    persona_ids = list(summary["representatives"])
    df_norm = normalize_process_metrics(
        pd.concat([df_human.loc[persona_ids], df_condition.loc[persona_ids + ["base"]]], keys=["human", "agent"]),
        pd.read_parquet(config.PROCESS_METRICS_PATH),
    )
    lines = zip(
        ["Persona", "Fine-tuned Agent", "Base Agent"],
        df_norm.loc[[("human", persona_id), ("agent", persona_id), ("agent", "base")]].to_numpy(dtype=float),
        [color, color, "magenta"],
        ["-", "--", ":"],
    )
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist() + [0]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax = cast(PolarAxes, ax)

    # Plot the persona, the fine-tuned agent, and the base agent.
    for label, values, color, linestyle in lines:
        ax.plot(angles, values.tolist() + [values[0]], color=color, linestyle=linestyle, label=label)

    # Configure axes.
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    set_radar_range(ax, df_norm.to_numpy())
    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([config.PROCESS_METRICS_MAPPING[metric] for metric in metrics])
    ax.tick_params(axis="x", pad=8)
    ax.set_title(f"Process Metrics: Cluster {cluster_id} Representative", y=1.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)

    # Align the metric names outward from the circle.
    for tick_label, angle in zip(ax.get_xticklabels(), angles[:-1]):
        tick_label.set_horizontalalignment("center" if np.isclose(np.sin(angle), 0) else "left" if np.sin(angle) > 0 else "right")

    # Save plot.
    plot_path = Path(str(config.CASE_STYLE_RADAR_PLOT_PATH).format(persona_id=persona_id))
    fig.savefig(plot_path)
    logging.info("Successfully saved %s case style radar plot to %s", persona_id, plot_path)
    plt.close(fig)


def run_case_visualizations() -> None:
    """Execute visualization generations of the cases."""
    logging.info("Starting case visualizations generation...")

    config.RESULTS_CASE_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Set up a consistent plot style globally.
    utils.setup_plot_style()

    # Fix the SVG IDs for reproducible files.
    plt.rcParams["svg.hashsalt"] = str(config.RANDOM_SEED)

    # Make the board fonts available to cairosvg.
    os.environ["FONTCONFIG_FILE"] = _write_board_font_config()

    # Execute each visualization generation.
    summary = json.loads(config.CASE_SUMMARY_PATH.read_text(encoding="utf-8"))

    for persona_id in summary["representatives"]:
        _plot_case_decision_difference(persona_id)
        _plot_case_style_radar(persona_id)

    logging.info("Successfully generated case visualizations.")


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, required=True, choices=["imitation", "reproduction", "skill", "case"])
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Visualizations process execution.
    if args.target == "imitation":
        run_imitation_visualizations()

    elif args.target == "reproduction":
        run_reproduction_visualizations()

    elif args.target == "skill":
        run_skill_visualizations()

    else:
        run_case_visualizations()
