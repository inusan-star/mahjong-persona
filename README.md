# Mahjong Persona

This repository provides a framework for building Mahjong AI agents that imitate specific player personas through behavior cloning.

## Environment Setup

### 1. Create and Activate Conda Environment

Use the provided `environment.yml` to create and activate the environment. This will install Python 3.9, project dependencies, and all necessary tools.

```bash
conda env create -f environment.yml
conda activate mahjong-persona
```

### 2. Install mjx-convert

Clone and install our custom fork of the [official mjx-convert](https://github.com/mjx-project/mjx-convert), which is required for log conversion.

```bash
git clone -b mahjong --single-branch https://github.com/inusan-star/mjx-convert.git
cd mjx-convert
make install
pip install .
cd ..
```

## Data Preparation

### 1. Place mjlog Files

Download Tenhou `.mjlog` files and place them into the `data/mjlogs/` directory, organized by year. For project reproducibility, the `data/meta/` directory contains yearly ID lists (`mjlog_list_{YYYY}.txt`) that specify the `.mjlog` files used in this project.

```bash
mkdir -p data/mjlogs/{2016..2025}
# Place .mjlog files into their respective year directories
```

### 2. Convert mjlog to JSON

Convert the `.mjlog` files to JSON format using the `mjx-convert` tool. The output files will be generated in the `data/json_logs/` directory.

```bash
python src/data/mjlog_converter.py
```

### 3. Initialize Database Schema

Initialize the DuckDB database. The output database file will be generated at `data/db/mahjong.duckdb`.

```bash
python src/db/db_initializer.py
```

### 4. Data Ingestion into Database

Ingest the converted JSON files into DuckDB to populate the `games`, `game_results`, and `round_player_stats` tables.

```bash
python src/db/data_ingestor.py
```

## Play Style Analysis

### 1. Calculate Process Metrics

Calculate player process metrics from raw database statistics and perform minimum volume filtering.

```bash
python src/analysis/metrics_calculator.py
```

**Output Files:**

- `data/artifacts/process_metrics.parquet`: Process metrics matrix for valid players.
- `results/analysis/summaries/process_metrics_summary.json`: Ingestion and filtering summary statistics.
- `results/analysis/tables/process_metrics_description.csv`: Descriptive statistics summary table of process metrics.
- `results/analysis/tables/volume_filtering_stats.csv`: Player distribution across different round thresholds.

### 2. Reduce Dimensions via PCA

Standardize the calculated process metrics and apply Principal Component Analysis (PCA) to project the multi-dimensional style features into a lower-dimensional space.

```bash
python src/analysis/pca_reducer.py
```

**Output Files:**

- `data/artifacts/scaler.pkl`: Pickled StandardScaler instance for inference.
- `data/artifacts/pca_model.pkl`: Pickled optimal PCA model instance.
- `data/artifacts/pca_features.parquet`: Dimensionally reduced principal components matrix.
- `results/analysis/summaries/pca_features_summary.json`: PCA configuration and variance metrics summary.
- `results/analysis/tables/pca_variance_stats.csv`: Full eigenvalues and cumulative explained variance ratio table.
- `results/analysis/tables/pca_factor_loadings.csv`: Factor loadings mapping metrics onto principal components.

### 3. Probabilistic Style Clustering via GMM

Evaluate the optimal number of style clusters using BIC/AIC criteria and fit a Gaussian Mixture Model (GMM) to compute probabilistic soft assignments for each player.

```bash
python src/analysis/style_clusterer.py
```

**Output Files:**

- `data/artifacts/gmm_model.pkl`: Pickled optimal Gaussian Mixture Model instance.
- `data/artifacts/clustering_features.parquet`: Projected features matrix containing hard cluster IDs and soft responsibilities.
- `results/analysis/summaries/clustering_features_summary.json`: GMM model selection results and criteria scores summary.
- `results/analysis/tables/gmm_evaluation_stats.csv`: BIC and AIC scores computed across the tested component range.
- `results/analysis/tables/gmm_cluster_centers.csv`: Cluster center coordinates in PCA space along with mixing coefficients.
- `results/analysis/tables/gmm_cluster_original_metrics.csv`: Soft-assignment weighted means mapped back to original process metrics.

### 4. Evaluate Cluster Performance

Evaluate the absolute gameplay strength, statistical significance, and inter-cluster matchup compatibility matrices for each style cluster.

```bash
python src/analysis/strength_evaluator.py
```

**Output Files:**

- `results/analysis/summaries/cluster_strength_significance_summary.json`: ANOVA test results, p-values, effect sizes, and standard deviations summary.
- `results/analysis/tables/cluster_strength_stats.csv`: Absolute strength metrics including average ranks and scores per cluster.
- `results/analysis/tables/cluster_matchup_stats.csv`: Direct head-to-head matchup win-loss records and score matrices across clusters.

### 5. Generate External Player Statistics Template

Generate a CSV template for external player statistics. Populate this template with player statistics across arbitrary periods to project them into the learned style space and predict their persona classifications.

```bash
python src/analysis/template_generator.py
```

After generating the file, input your target external player statistics formatted as follows:

```csv
period,player_name,call_rate,riichi_rate,win_rate,deal_in_rate,avg_win_score,avg_deal_in_score
2024,Player_A,0.35,0.20,0.22,0.12,6500,5000
2024,Player_B,0.15,0.25,0.18,0.10,7200,5500
2025,Player_A,0.32,0.22,0.24,0.10,6800,4800
```

**Output Files:**

- `data/raw/player_stats.csv`: Blank input CSV template for external player statistics evaluation.

### 6. Map External Player Statistics

Map external player statistics into the learned space to predict cluster assignments, analyze macro distribution ratios across periods, and evaluate long-term style stability.

```bash
python src/analysis/player_mapper.py
```

**Output Files:**

- `results/analysis/summaries/external_player_mapping_summary.json`: Ingestion overview and macro-level macro stability statistics summary.
- `results/analysis/tables/external_player_cluster_assignments.csv`: Hard cluster assignments and soft responsibilities mapped per player and period.
- `results/analysis/tables/external_player_period_cluster_distribution.csv`: Volumetric distribution ratios of style classifications aggregated per period.
- `results/analysis/tables/external_player_cluster_stability.csv`: Longitudinal tracking metrics evaluating consistency of style classifications over time.

### 7. Select Target Personas

Select representative target players (pure, hybrid, and random archetypes) based on the topology of the Gaussian Mixture Model (GMM) responsibilities.

```bash
python src/analysis/persona_selector.py
```

**Output Files:**

- `results/analysis/summaries/target_personas_summary.json`: Aggregated summary counts of the selected pure, hybrid, and random target personas.
- `results/analysis/tables/target_personas.csv`: Detailed feature profiles and selection categories for the final representative target players.

### 8. Generate Analysis Visualizations

Generate visualization plots for the play style analysis.

```bash
python src/analysis/results_visualizer.py
```

**Output Files:**

- `results/analysis/figures/volume_filtering_stats_plot.png`: Line plot evaluating player retention counts across varying round volume filtering thresholds.
- `results/analysis/figures/pca_variance_stats_plot.png`: Dual-axis bar and line chart illustrating individual and cumulative explained variance ratios per principal component.
- `results/analysis/figures/pca_factor_loadings_plot.png`: Horizontal bar chart breaking down structural factor loadings of mahjong process metrics onto primary components.
- `results/analysis/figures/gmm_evaluation_stats_plot.png`: Information criteria (AIC/BIC) line curves identifying the optimal Gaussian mixture component count topology.
- `results/analysis/figures/gmm_clusters_scatter_plot.png`: Two-dimensional scatter plot displaying baseline Tenhou GMM clusters, weights, and 95% confidence intervals in style space.
- `results/analysis/figures/gmm_cluster_original_metrics_plot.png`: Multidimensional radar profile chart tracking normalized baseline process metrics for each style classification.
- `results/analysis/figures/cluster_strength_stats_plot.png`: Subplot bar charts comparing empirical performance and absolute strength (average rank and final score) across style clusters.
- `results/analysis/figures/cluster_matchup_stats_plot.png`: Symmetric cross-matchup heatmaps evaluating operational compatibility, rank, and final score deviations against opponents.
- `results/analysis/figures/external_player_cluster_assignments_plot.png`: High-fidelity empirical scatter plot mapping external player distributions over baseline Tenhou GMM confidence boundaries.
- `results/analysis/figures/external_player_period_cluster_distribution_plot.png`: Stacked volumetric bar chart tracing macro-level distribution ratio migrations of style classifications across historical periods.
- `results/analysis/figures/external_player_cluster_stability_plot.png`: Longitudinal consistency tracking histogram analyzing major style classification retention density over multi-period horizons.
- `results/analysis/figures/target_personas_plot.png`: High-fidelity spatial diagnostic scatter plot isolating and highlighting the localized topology of selected pure, hybrid, and random archetype players.
