import json
import logging
from pathlib import Path
import pickle
from typing import cast

from matplotlib.axes import Axes
from matplotlib.patches import Ellipse
from matplotlib.projections.polar import PolarAxes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.config as config
import src.utils as utils


def normalize_process_metrics(df_metrics: pd.DataFrame, df_raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize process metrics so that the 1st and 99th percentiles of all players become 0.1 and 1.0."""
    metrics = config.PROCESS_METRICS_COLS
    q01, q99 = df_raw[metrics].quantile([0.01, 0.99]).values

    return ((df_metrics[metrics] - q01) / (q99 - q01) * 0.9 + 0.1).fillna(0.5)


def set_radar_range(ax: PolarAxes, values: np.ndarray) -> None:
    """Set the radial range covering 0 to 1 and the values in multiples of 0.2 with grid circles every 0.2."""
    lower = min(0.0, np.floor(np.round(values.min() / 0.2, 6)) * 0.2)
    upper = max(1.0, np.ceil(np.round(values.max() / 0.2, 6)) * 0.2)
    ax.set_ylim(lower, upper)
    ax.set_yticks(np.round(np.arange(lower + 0.2, upper + 0.1, 0.2), 1))


def draw_gmm_ellipse(center_coords: np.ndarray, covariance_matrix: np.ndarray, ax: Axes, **kwargs) -> None:
    """Draw a 95% confidence ellipse for a GMM cluster."""
    scale = np.sqrt(-2 * np.log(0.05))

    if covariance_matrix.shape == (2, 2):
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
        descending_order = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[descending_order]
        eigenvectors = eigenvectors[:, descending_order]
        rotation_angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
        ellipse_width, ellipse_height = 2 * scale * np.sqrt(eigenvalues)

    else:
        rotation_angle = 0
        ellipse_width = 2 * scale * np.sqrt(covariance_matrix[0])
        ellipse_height = 2 * scale * np.sqrt(covariance_matrix[1])

    ellipse_patch = Ellipse(
        xy=(float(center_coords[0]), float(center_coords[1])),
        width=ellipse_width,
        height=ellipse_height,
        angle=rotation_angle,
        **kwargs,
    )
    ax.add_patch(ellipse_patch)


def plot_volume_filtering_stats() -> None:
    """Plot the volume filtering statistics."""
    logging.info("Plotting volume filtering stats...")

    # Load statistics.
    df = pd.read_csv(config.VOLUME_FILTERING_STATS_PATH)

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot line.
    ax.plot(df["round_threshold"], df["player_count"], marker="o", linestyle="-")

    # Configure axes.
    ax.set_xlabel("Round Threshold")
    ax.set_ylabel("Player Count")

    # Plot threshold line.
    ax.axvline(
        x=config.MIN_ROUNDS_THRESHOLD,
        color="magenta",
        linestyle="--",
        label="Selected Threshold",
    )

    # Set legend.
    ax.set_title("Player Count vs. Round Threshold")
    ax.legend()

    # Save plot.
    fig.savefig(config.VOLUME_FILTERING_STATS_PLOT_PATH)
    logging.info("Successfully saved volume filtering stats plot to %s", config.VOLUME_FILTERING_STATS_PLOT_PATH)
    plt.close(fig)


def plot_pca_variance_stats() -> None:
    """Plot the PCA variance statistics."""
    logging.info("Plotting PCA variance stats...")

    # Load statistics.
    df = pd.read_csv(config.PCA_VARIANCE_STATS_PATH)

    # Initialize figure.
    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Plot bar.
    ax1.bar(
        df["principal_component"],
        df["explained_variance_ratio"],
        alpha=0.7,
        label="Individual Explained Variance Ratio",
    )

    # Configure left axes.
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Individual Explained Variance Ratio")
    ax1.set_ylim(0, 1.0)
    ax1.set_yticks(np.linspace(0, 1.0, 6))

    # Initialize twin figure.
    ax2 = ax1.twinx()

    # Plot line.
    ax2.plot(
        df["principal_component"],
        df["cumulative_explained_variance"],
        marker="o",
        label="Cumulative Explained Variance Ratio",
    )

    # Configure right axes.
    ax2.set_ylabel("Cumulative Explained Variance Ratio")
    ax2.set_ylim(0, 1.0)
    ax2.set_yticks(np.linspace(0, 1.0, 6))
    ax2.spines["top"].set_visible(False)

    # Plot threshold line.
    ax1.axvline(
        x=config.OPTIMAL_PCA_COMPONENTS - 1,
        color="magenta",
        linestyle="--",
        label="Selected Components",
    )

    # Set legends.
    fig.suptitle("PCA Explained Variance Ratio")
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center right")

    # Save plot.
    fig.savefig(config.PCA_VARIANCE_STATS_PLOT_PATH)
    logging.info("Successfully saved PCA variance stats plot to %s", config.PCA_VARIANCE_STATS_PLOT_PATH)
    plt.close(fig)


def plot_pca_factor_loadings() -> None:
    """Plot the PCA factor loadings."""
    logging.info("Plotting PCA factor loadings...")

    # Load statistics.
    df = pd.read_csv(config.PCA_FACTOR_LOADINGS_PATH)
    df_t = df.set_index("principal_component").T
    df_t.index = [config.PROCESS_METRICS_MAPPING.get(str(label), str(label)) for label in df_t.index]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot horizontal bar.
    df_t.plot(kind="barh", ax=ax, edgecolor="white")

    # Plot zero line.
    ax.axvline(x=0, color="black", linewidth=1.5, linestyle="--", alpha=0.6)

    # Configure axes.
    ax.set_title("PCA Loadings")
    ax.set_xlabel("Loading (Eigenvector Coefficient)")
    ax.set_ylabel("Process Metrics")
    ax.legend(title="Principal Component")

    # Save plot.
    fig.savefig(config.PCA_FACTOR_LOADINGS_PLOT_PATH)
    logging.info("Successfully saved PCA factor loadings plot to %s", config.PCA_FACTOR_LOADINGS_PLOT_PATH)
    plt.close(fig)


def plot_gmm_evaluation_stats() -> None:
    """Plot the GMM evaluation statistics."""
    logging.info("Plotting GMM evaluation stats...")

    # Load statistics.
    df = pd.read_csv(config.GMM_EVALUATION_STATS_PATH)
    with open(config.CLUSTERING_FEATURES_SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    selected_component_count = summary["selected_component_count"]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot lines.
    ax.plot(df["component_count"], df["bic"], marker="o", linestyle="-", label="BIC")
    ax.plot(df["component_count"], df["aic"], marker="s", linestyle="-", label="AIC")

    # Plot threshold line.
    ax.axvline(
        x=selected_component_count,
        color="magenta",
        linestyle="--",
        label="Selected Components",
    )

    # Configure axes.
    ax.set_title("GMM Model Selection")
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Criterion Score")
    ax.set_xticks(df["component_count"])
    ax.legend()

    # Save plot.
    fig.savefig(config.GMM_EVALUATION_STATS_PLOT_PATH)
    logging.info("Successfully saved GMM evaluation stats plot to %s", config.GMM_EVALUATION_STATS_PLOT_PATH)
    plt.close(fig)


def plot_gmm_clusters_scatter() -> None:
    """Plot the GMM clusters scatter."""
    logging.info("Plotting GMM clusters scatter...")

    # Load features and model.
    df_features = pd.read_parquet(config.CLUSTERING_FEATURES_PATH)
    with open(config.GMM_MODEL_PATH, "rb") as f:
        gmm = pickle.load(f)

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 6.5))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(cmap.N)]

    for cluster_id in range(gmm.n_components):
        cluster_data = df_features[df_features["cluster_id"] == cluster_id]
        color = colors[cluster_id % len(colors)]

        # Plot scatter.
        ax.scatter(
            cluster_data["pc_1"],
            cluster_data["pc_2"],
            s=20,
            alpha=0.4,
            color=color,
            label=f"Cluster {cluster_id} (Weight {gmm.weights_[cluster_id]:.2f})",
        )

        # Plot ellipse.
        draw_gmm_ellipse(
            center_coords=gmm.means_[cluster_id],
            covariance_matrix=gmm.covariances_[cluster_id],
            ax=ax,
            edgecolor=color,
            facecolor="none",
            alpha=0.9,
            linewidth=3,
            zorder=4,
        )

        # Plot center.
        ax.scatter(gmm.means_[cluster_id][0], gmm.means_[cluster_id][1], s=200, color=color, marker="X", edgecolors="black", linewidths=1.5, zorder=5)

    # Configure axes.
    ax.set_title("GMM Clusters in PCA Space")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    # Save plot.
    fig.savefig(config.GMM_CLUSTERS_SCATTER_PLOT_PATH)
    logging.info("Successfully saved GMM clusters scatter plot to %s", config.GMM_CLUSTERS_SCATTER_PLOT_PATH)
    plt.close(fig)


def plot_gmm_cluster_original_metrics() -> None:
    """Plot the GMM cluster original metrics."""
    logging.info("Plotting GMM cluster original metrics...")

    # Load metrics.
    df_centers = pd.read_csv(config.GMM_CLUSTER_ORIGINAL_METRICS_PATH)
    df_raw = pd.read_parquet(config.PROCESS_METRICS_PATH)
    metrics = config.PROCESS_METRICS_COLS

    # Normalize metrics.
    df_norm = normalize_process_metrics(df_centers, df_raw)
    overall_mean_norm = normalize_process_metrics(pd.DataFrame([df_raw[metrics].mean()]), df_raw).iloc[0]

    # Setup radar geometry.
    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist() + [0]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax = cast(PolarAxes, ax)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    set_radar_range(ax, np.append(df_norm.to_numpy(), overall_mean_norm.to_numpy()))
    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([config.PROCESS_METRICS_MAPPING.get(metric, metric) for metric in metrics])
    ax.tick_params(axis="x", pad=8)

    # Plot radar chart.
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(cmap.N)]

    overall_values = overall_mean_norm.tolist() + [overall_mean_norm.iloc[0]]

    ax.plot(
        angles,
        overall_values,
        color="magenta",
        linestyle="--",
        linewidth=3,
        label="Overall Average",
    )

    for cluster_label, row in zip(df_centers["cluster_id"], df_norm.to_numpy()):
        values = row.tolist() + [row[0]]
        cluster_id = int(str(cluster_label).rsplit("_", maxsplit=1)[-1])
        color = colors[cluster_id % 10]
        ax.plot(angles, values, color=color, label=f"Cluster {cluster_id}")

    # Configure axes.
    ax.set_title("Normalized Process Metrics of Clusters", y=1.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)

    # Save plot.
    fig.savefig(config.GMM_CLUSTER_ORIGINAL_METRICS_PLOT_PATH)
    plt.close(fig)
    logging.info(
        "Successfully saved GMM cluster original metrics plot to %s",
        config.GMM_CLUSTER_ORIGINAL_METRICS_PLOT_PATH,
    )


def _plot_cluster_strength(column: str, metric: str, theoretical_average: float, title: str, value_format: str, plot_path: Path) -> None:
    """Plot the cluster strength of a metric."""
    logging.info("Plotting cluster strength %s...", metric)

    # Load statistics.
    df = pd.read_csv(config.CLUSTER_STRENGTH_STATS_PATH)
    with open(config.CLUSTER_STRENGTH_SIGNIFICANCE_SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("tab10")
    labels = [f"Cluster {int(cid)}" for cid in df["cluster_id"]]

    # Plot means with 95% confidence intervals clustered by player.
    errors = [summary[metric]["confidence_intervals"][str(int(cid))] for cid in df["cluster_id"]]

    for i, (label, value, error) in enumerate(zip(labels, df[column], errors)):
        ax.errorbar(label, value, yerr=error, fmt="o", color=cmap(i), markersize=10, capsize=8, elinewidth=2.5)
        ax.annotate(value_format.format(value), xy=(i, value + error), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom")

    # Plot theoretical average line.
    ax.axhline(y=theoretical_average, color="magenta", linestyle="--", linewidth=2, label="Theoretical Average")

    # Configure axes.
    ax.margins(x=0.15, y=0.2)
    ax.set_title(f"Cluster {title} with 95% Confidence Intervals")
    ax.set_ylabel(title)
    ax.legend()

    # Save plot.
    fig.savefig(plot_path)
    logging.info("Successfully saved cluster strength %s plot to %s", metric, plot_path)
    plt.close(fig)


def _plot_cluster_matchup(
    column: str, theoretical_average: float, default_deviation: float, cmap: str, title: str, value_format: str, plot_path: Path
) -> None:
    """Plot the cluster matchup of a metric."""
    logging.info("Plotting cluster matchup %s...", title.lower())

    # Load statistics.
    df = pd.read_csv(config.CLUSTER_MATCHUP_STATS_PATH)
    pivot = df.pivot(index="target_cluster", columns="opponent_cluster", values=column)

    # Calculate the symmetric color range around the theoretical average.
    deviation = np.abs(pivot.values - theoretical_average).max()
    deviation = deviation if deviation > 0 else default_deviation
    vmin, vmax = theoretical_average - deviation, theoretical_average + deviation

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(7, 5.5))

    # Plot heatmap.
    image = ax.imshow(pivot.values, cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(image, ax=ax, label=f"{title} vs. Opponent")

    # Plot values.
    cluster_labels = [f"Cluster {int(c)}" for c in pivot.columns]

    for i in range(len(cluster_labels)):
        for j in range(len(cluster_labels)):
            value = pivot.values[i, j]
            text_color = "white" if (value - vmin) / (vmax - vmin) > 0.65 else "black"
            ax.text(j, i, value_format.format(value), ha="center", va="center", color=text_color)

    # Configure axes.
    ax.set_title(f"Cluster Matchup {title}")
    ax.set_xlabel("Opponent Cluster")
    ax.set_ylabel("Target Cluster")
    ax.set_xticks(np.arange(len(cluster_labels)))
    ax.set_yticks(np.arange(len(cluster_labels)))
    ax.set_xticklabels(cluster_labels)
    ax.set_yticklabels(cluster_labels)
    ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Save plot.
    fig.savefig(plot_path)
    logging.info("Successfully saved cluster matchup %s plot to %s", title.lower(), plot_path)
    plt.close(fig)


def plot_cluster_strength_rank() -> None:
    """Plot the cluster strength rank."""
    _plot_cluster_strength("avg_rank", "rank", 2.50, "Average Rank", "{:.4f}", config.CLUSTER_STRENGTH_RANK_PLOT_PATH)


def plot_cluster_strength_score() -> None:
    """Plot the cluster strength score."""
    _plot_cluster_strength("avg_score", "final_score", 25000, "Average Final Score", "{:.0f}", config.CLUSTER_STRENGTH_SCORE_PLOT_PATH)


def plot_cluster_matchup_rank() -> None:
    """Plot the cluster matchup rank."""
    _plot_cluster_matchup("avg_rank_vs_opponent", 2.50, 0.05, "Blues", "Average Rank", "{:.3f}", config.CLUSTER_MATCHUP_RANK_PLOT_PATH)


def plot_cluster_matchup_score() -> None:
    """Plot the cluster matchup score."""
    _plot_cluster_matchup("avg_score_vs_opponent", 25000, 500, "Greens", "Average Final Score", "{:.0f}", config.CLUSTER_MATCHUP_SCORE_PLOT_PATH)


def plot_external_player_cluster_assignments() -> None:
    """Plot the external player cluster assignments."""
    logging.info("Plotting external player cluster assignments...")

    # Load assignments and model.
    df = pd.read_csv(config.EXTERNAL_PLAYER_CLUSTER_ASSIGNMENTS_PATH)
    with open(config.GMM_MODEL_PATH, "rb") as f:
        gmm = pickle.load(f)

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 6.5))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(cmap.N)]

    # Plot zero axes.
    ax.axhline(y=0, color="black", linestyle="--", linewidth=1.0, alpha=0.4, zorder=1)
    ax.axvline(x=0, color="black", linestyle="--", linewidth=1.0, alpha=0.4, zorder=1)

    # Plot background.
    for cluster_id in range(gmm.n_components):
        color = colors[cluster_id % len(colors)]

        draw_gmm_ellipse(
            center_coords=gmm.means_[cluster_id],
            covariance_matrix=gmm.covariances_[cluster_id],
            ax=ax,
            edgecolor=color,
            facecolor="none",
            linestyle=":",
            alpha=0.6,
            linewidth=2,
            zorder=2,
        )
        ax.scatter(
            gmm.means_[cluster_id][0],
            gmm.means_[cluster_id][1],
            s=150,
            color=color,
            marker="X",
            edgecolors="black",
            linewidths=1.5,
            alpha=0.6,
            zorder=3,
        )

    # Plot scatter.
    for cluster_id in range(gmm.n_components):
        cluster_data = df[df["cluster_id"] == cluster_id]
        color = colors[cluster_id % len(colors)]

        ax.scatter(
            cluster_data["pc_1"],
            cluster_data["pc_2"],
            s=40,
            alpha=0.8,
            color=color,
            edgecolors="black",
            linewidths=0.5,
            label=f"Cluster {cluster_id}",
            zorder=4,
        )

    # Configure axes.
    ax.set_title("External Player Cluster Assignments in PCA Space")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)

    # Save plot.
    fig.savefig(config.EXTERNAL_PLAYER_CLUSTER_ASSIGNMENTS_PLOT_PATH)
    logging.info(
        "Successfully saved external player cluster assignments plot to %s",
        config.EXTERNAL_PLAYER_CLUSTER_ASSIGNMENTS_PLOT_PATH,
    )
    plt.close(fig)


def plot_external_player_period_cluster_distribution() -> None:
    """Plot the external player period cluster distribution."""
    logging.info("Plotting external player period cluster distribution...")

    # Load statistics.
    df = pd.read_csv(config.EXTERNAL_PLAYER_PERIOD_CLUSTER_DISTRIBUTION_PATH)
    pivot_df = df.pivot(index="period", columns="cluster_id", values="cluster_ratio").fillna(0.0)
    pivot_df.columns = [f"Cluster {cluster_id}" for cluster_id in pivot_df.columns]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(pivot_df.shape[1])]

    # Plot stacked bar.
    pivot_df.plot(kind="bar", stacked=True, ax=ax, color=colors, alpha=0.8, edgecolor="white")

    # Configure axes.
    ax.set_title("External Player Period Cluster Distribution")
    ax.set_xlabel("Period")
    ax.set_ylabel("Player Ratio")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.setp(ax.get_xticklabels(), rotation=0)

    # Save plot.
    fig.savefig(config.EXTERNAL_PLAYER_PERIOD_CLUSTER_DISTRIBUTION_PLOT_PATH)
    logging.info(
        "Successfully saved external player period cluster distribution plot to %s",
        config.EXTERNAL_PLAYER_PERIOD_CLUSTER_DISTRIBUTION_PLOT_PATH,
    )
    plt.close(fig)


def plot_external_player_cluster_stability() -> None:
    """Plot the external player cluster stability."""
    logging.info("Plotting external player cluster stability...")

    # Load statistics.
    df = pd.read_csv(config.EXTERNAL_PLAYER_CLUSTER_STABILITY_PATH)
    df_multi = df[df["period_count"] >= 2]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot histogram.
    ax.hist(
        df_multi["mode_cluster_ratio"],
        bins=np.linspace(0, 1.0, 11).tolist(),
        alpha=0.7,
        edgecolor="black",
        label="Player Count",
    )

    # Plot mean line.
    mean_ratio = float(df_multi["mode_cluster_ratio"].mean()) if not df_multi.empty else 0.0
    ax.axvline(
        x=mean_ratio,
        color="magenta",
        linestyle="--",
        label="Mean Mode Cluster Ratio",
    )

    # Configure axes.
    ax.set_title("External Player Cluster Stability (Players with 2+ Periods)")
    ax.set_xlabel("Mode Cluster Ratio")
    ax.set_ylabel("Player Count")
    ax.set_xlim(0, 1.0)
    ax.legend()

    # Save plot.
    fig.savefig(config.EXTERNAL_PLAYER_CLUSTER_STABILITY_PLOT_PATH)
    logging.info(
        "Successfully saved external player cluster stability plot to %s",
        config.EXTERNAL_PLAYER_CLUSTER_STABILITY_PLOT_PATH,
    )
    plt.close(fig)


def plot_target_personas() -> None:
    """Plot the target personas."""
    logging.info("Plotting target personas...")

    # Load statistics.
    df_all = pd.read_parquet(config.CLUSTERING_FEATURES_PATH)
    df_targets = pd.read_csv(config.TARGET_PERSONAS_PATH)

    with open(config.GMM_MODEL_PATH, "rb") as f:
        gmm = pickle.load(f)

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(9, 7.5))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(cmap.N)]

    # Plot zero axes.
    ax.axhline(y=0, color="black", linestyle="--", linewidth=1.0, alpha=0.4, zorder=1)
    ax.axvline(x=0, color="black", linestyle="--", linewidth=1.0, alpha=0.4, zorder=1)

    # Plot base scatter.
    for cluster_id in sorted(df_all["cluster_id"].unique()):
        cluster_data = df_all[df_all["cluster_id"] == cluster_id]
        color = colors[int(cluster_id) % len(colors)]
        ax.scatter(
            cluster_data["pc_1"],
            cluster_data["pc_2"],
            s=15,
            color=color,
            alpha=0.15,
            label=f"Cluster {int(cluster_id)} Population",
            zorder=2,
        )

    # Plot background.
    for cluster_id in range(gmm.n_components):
        color = colors[cluster_id % len(colors)]

        draw_gmm_ellipse(
            center_coords=gmm.means_[cluster_id],
            covariance_matrix=gmm.covariances_[cluster_id],
            ax=ax,
            edgecolor=color,
            facecolor="none",
            linestyle="--",
            alpha=0.8,
            linewidth=2,
            zorder=3,
        )
        ax.scatter(
            gmm.means_[cluster_id][0],
            gmm.means_[cluster_id][1],
            s=120,
            color=color,
            marker="X",
            edgecolors="black",
            linewidths=1.5,
            zorder=6,
        )

    # Plot first scatter.
    df_pure = df_targets.loc[df_targets["selection_category"].str.startswith("pure_")].copy()
    for cluster_id in sorted(df_pure["cluster_id"].unique()):
        pure_cluster_data = df_pure[df_pure["cluster_id"] == cluster_id]
        color = colors[int(cluster_id) % len(colors)]
        ax.scatter(
            pure_cluster_data["pc_1"],
            pure_cluster_data["pc_2"],
            s=80,
            facecolors="none",
            edgecolors=color,
            linewidths=2.5,
            marker="o",
            label=f"Selected Pure (Cluster {int(cluster_id)})",
            zorder=4,
        )

    # Plot second scatter.
    df_hybrid = df_targets[df_targets["selection_category"].str.startswith("hybrid_")]
    hybrid_color = colors[len(sorted(df_all["cluster_id"].unique())) % len(colors)]
    ax.scatter(
        df_hybrid["pc_1"],
        df_hybrid["pc_2"],
        s=100,
        color=hybrid_color,
        marker="^",
        edgecolors="black",
        linewidths=0.5,
        label="Selected Hybrid",
        zorder=5,
    )

    # Plot third scatter.
    df_random = df_targets[df_targets["selection_category"] == "random"]
    random_color = colors[(len(sorted(df_all["cluster_id"].unique())) + 1) % len(colors)]
    ax.scatter(
        df_random["pc_1"],
        df_random["pc_2"],
        s=90,
        color=random_color,
        marker="s",
        edgecolors="black",
        linewidths=0.5,
        label="Selected Random",
        zorder=5,
    )

    # Configure axes.
    ax.set_title("Target Personas in PCA Space")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=11)

    # Save plot.
    fig.savefig(config.TARGET_PERSONAS_PLOT_PATH)
    logging.info("Successfully saved target personas plot to %s", config.TARGET_PERSONAS_PLOT_PATH)
    plt.close(fig)


def run_visualizations() -> None:
    """Execute all visualization generations."""
    logging.info("Starting visualizations generation...")

    config.RESULTS_ANALYSIS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Set up a consistent plot style globally.
    utils.setup_plot_style()

    # Execute each visualization generation.
    plot_volume_filtering_stats()
    plot_pca_variance_stats()
    plot_pca_factor_loadings()
    plot_gmm_evaluation_stats()
    plot_gmm_clusters_scatter()
    plot_gmm_cluster_original_metrics()
    plot_cluster_strength_rank()
    plot_cluster_strength_score()
    plot_cluster_matchup_rank()
    plot_cluster_matchup_score()
    plot_external_player_cluster_assignments()
    plot_external_player_period_cluster_distribution()
    plot_external_player_cluster_stability()
    plot_target_personas()

    logging.info("Successfully generated all visualizations.")


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Visualizations process execution.
    run_visualizations()
