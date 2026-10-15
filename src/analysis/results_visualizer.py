import json
import logging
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
        color="red",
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
        color="red",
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
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot horizontal bar.
    df_t.plot(kind="barh", ax=ax, edgecolor="white")

    # Plot threshold line.
    ax.axvline(x=0, color="black", linewidth=1.5, linestyle="--", alpha=0.6)

    # Configure axes.
    ax.set_title("PCA Factor Loadings")
    ax.set_xlabel("Factor Loading")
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
        color="red",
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
    fig, ax = plt.subplots(figsize=(10, 8))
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
            label=f"Cluster {cluster_id} ({gmm.weights_[cluster_id]:.1%})",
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
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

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
    q01, q99 = df_raw[metrics].quantile([0.01, 0.99]).values
    df_norm = (df_centers[metrics] - q01) / (q99 - q01) * 0.9 + 0.1
    df_norm = df_norm.clip(0.1, 1.0).fillna(0.5)

    overall_mean = df_raw[metrics].mean()
    overall_mean_norm = (overall_mean - q01) / (q99 - q01) * 0.9 + 0.1
    overall_mean_norm = overall_mean_norm.clip(0.1, 1.0).fillna(0.5)

    # Setup radar geometry.
    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist() + [0]

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax = cast(PolarAxes, ax)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([config.PROCESS_METRICS_MAPPING.get(metric, metric) for metric in metrics])

    # Plot radar chart.
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(cmap.N)]

    overall_values = overall_mean_norm.tolist() + [overall_mean_norm.iloc[0]]

    ax.plot(
        angles,
        overall_values,
        color="black",
        linestyle="--",
        linewidth=3,
        label="Overall Average",
    )

    for i, row in df_norm.iterrows():
        values = row.tolist() + [row.iloc[0]]
        cluster_id = int(str(df_centers.iloc[i]["cluster_id"]).rsplit("_", maxsplit=1)[-1])
        color = colors[cluster_id % 10]
        ax.plot(angles, values, color=color, label=f"Cluster {cluster_id}")

    # Configure axes.
    ax.set_title("Cluster Profiles of Process Metrics", y=1.1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    # Save plot.
    fig.savefig(config.GMM_CLUSTER_ORIGINAL_METRICS_PLOT_PATH)
    plt.close(fig)
    logging.info(
        "Successfully saved GMM cluster original metrics plot to %s",
        config.GMM_CLUSTER_ORIGINAL_METRICS_PLOT_PATH,
    )


def plot_cluster_strength_stats() -> None:
    """Plot the cluster strength statistics."""
    logging.info("Plotting cluster strength stats...")

    # Load statistics.
    df = pd.read_csv(config.CLUSTER_STRENGTH_STATS_PATH)

    # Initialize figure with subplots.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(len(df))]

    # Plot first bars.
    bars_rank = ax1.bar([f"Cluster {int(cid)}" for cid in df["cluster_id"]], df["avg_rank"], color=colors, alpha=0.7)
    ax1.axhline(y=2.50, color="red", linestyle="--", linewidth=2, label="Theoretical Average")

    min_rank = df["avg_rank"].min()
    max_rank = df["avg_rank"].max()
    padding_rank = (max_rank - min_rank) * 0.5 if max_rank != min_rank else 0.05
    ax1.set_ylim(min_rank - padding_rank, max_rank + padding_rank)

    ax1.set_title("Average Rank")
    ax1.set_ylabel("Average Rank")
    ax1.legend()

    for bar_item in bars_rank:
        height = bar_item.get_height()
        ax1.annotate(
            f"{height:.4f}",
            xy=(bar_item.get_x() + bar_item.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    # Plot second bars.
    bars_score = ax2.bar([f"Cluster {int(cid)}" for cid in df["cluster_id"]], df["avg_score"], color=colors, alpha=0.7)
    ax2.axhline(y=25000, color="red", linestyle="--", linewidth=2, label="Theoretical Average")

    min_score = df["avg_score"].min()
    max_score = df["avg_score"].max()
    padding_score = (max_score - min_score) * 0.5 if max_score != min_score else 500
    ax2.set_ylim(min_score - padding_score, max_score + padding_score)

    ax2.set_title("Average Final Score")
    ax2.set_ylabel("Average Final Score")
    ax2.legend()

    for bar_item in bars_score:
        height = bar_item.get_height()
        ax2.annotate(
            f"{height:.0f}",
            xy=(bar_item.get_x() + bar_item.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    # Configure layout.
    fig.suptitle("Cluster Absolute Strength")
    fig.tight_layout()

    # Save plot.
    fig.savefig(config.CLUSTER_STRENGTH_STATS_PLOT_PATH)
    logging.info("Successfully saved cluster strength stats plot to %s", config.CLUSTER_STRENGTH_STATS_PLOT_PATH)
    plt.close(fig)


def plot_cluster_matchup_stats() -> None:
    """Plot the cluster matchup statistics."""
    logging.info("Plotting cluster matchup stats...")

    # Load statistics.
    df = pd.read_csv(config.CLUSTER_MATCHUP_STATS_PATH)
    pivot_rank = df.pivot(index="target_cluster", columns="opponent_cluster", values="avg_rank_vs_opponent")
    pivot_score = df.pivot(index="target_cluster", columns="opponent_cluster", values="avg_score_vs_opponent")

    # Initialize figure with subplots.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    rank_dev = np.abs(pivot_rank.values - 2.50).max()
    rank_dev = rank_dev if rank_dev > 0 else 0.05

    score_dev = np.abs(pivot_score.values - 25000).max()
    score_dev = score_dev if score_dev > 0 else 500

    # Plot first heatmap.
    im1 = ax1.imshow(pivot_rank.values, cmap="Blues", vmin=2.50 - rank_dev, vmax=2.50 + rank_dev)
    cbar1 = ax1.figure.colorbar(im1, ax=ax1)
    cbar1.ax.set_ylabel("Average Rank vs Opponent")

    cluster_labels = [f"Cluster {int(c)}" for c in pivot_rank.columns]

    ax1.set_xticks(np.arange(len(cluster_labels)))
    ax1.set_yticks(np.arange(len(cluster_labels)))
    ax1.set_xticklabels(cluster_labels)
    ax1.set_yticklabels(cluster_labels)
    ax1.set_title("Average Rank")
    ax1.set_xlabel("Opponent Cluster")
    ax1.set_ylabel("Target Cluster")
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(len(cluster_labels)):
        for j in range(len(cluster_labels)):
            val = pivot_rank.values[i, j]
            ax1.text(j, i, f"{val:.3f}", ha="center", va="center", color="black")

    # Plot second heatmap.
    im2 = ax2.imshow(pivot_score.values, cmap="Greens", vmin=25000 - score_dev, vmax=25000 + score_dev)
    cbar2 = ax2.figure.colorbar(im2, ax=ax2)
    cbar2.ax.set_ylabel("Average Final Score vs Opponent")

    ax2.set_xticks(np.arange(len(cluster_labels)))
    ax2.set_yticks(np.arange(len(cluster_labels)))
    ax2.set_xticklabels(cluster_labels)
    ax2.set_yticklabels(cluster_labels)
    ax2.set_title("Average Final Score")
    ax2.set_xlabel("Opponent Cluster")
    ax2.set_ylabel("Target Cluster")
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(len(cluster_labels)):
        for j in range(len(cluster_labels)):
            val = pivot_score.values[i, j]
            ax2.text(j, i, f"{val:.0f}", ha="center", va="center", color="black")

    # Configure layout.
    fig.suptitle("Cluster Matchup Compatibility")
    fig.tight_layout()

    # Save plot.
    fig.savefig(config.CLUSTER_MATCHUP_STATS_PLOT_PATH)
    logging.info("Successfully saved cluster matchup stats plot to %s", config.CLUSTER_MATCHUP_STATS_PLOT_PATH)
    plt.close(fig)


def plot_external_player_cluster_assignments() -> None:
    """Plot the external player cluster assignments."""
    logging.info("Plotting external player cluster assignments...")

    # Load assignments and model.
    df = pd.read_csv(config.EXTERNAL_PLAYER_CLUSTER_ASSIGNMENTS_PATH)
    with open(config.GMM_MODEL_PATH, "rb") as f:
        gmm = pickle.load(f)

    # Initialize figure.
    fig, ax = plt.subplots(figsize=(10, 8))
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
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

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
    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(pivot_df.shape[1])]

    # Plot stacked bar.
    pivot_df.plot(kind="bar", stacked=True, ax=ax, color=colors, alpha=0.8, edgecolor="white")

    # Configure axes.
    ax.set_title("External Player Period Cluster Distribution")
    ax.set_xlabel("Period")
    ax.set_ylabel("Cluster Ratio")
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

    # Plot threshold line.
    mean_ratio = float(df_multi["mode_cluster_ratio"].mean()) if not df_multi.empty else 0.0
    ax.axvline(
        x=mean_ratio,
        color="red",
        linestyle="--",
        label="Mean Mode Cluster Ratio",
    )

    # Configure axes.
    ax.set_title("External Player Cluster Stability")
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
    fig, ax = plt.subplots(figsize=(11, 9))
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
    df_pure = df_targets[df_targets["selection_category"].str.startswith("pure_")].copy()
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
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))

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
    plot_cluster_strength_stats()
    plot_cluster_matchup_stats()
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
