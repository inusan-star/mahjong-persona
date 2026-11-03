# Mahjong Persona

This repository provides a framework for building Mahjong AI agents that imitate specific player personas through behavior cloning.

## Project Structure

Each output file is annotated with the script that generates it in brackets.

<details>
<summary>Directory tree</summary>

```text
mahjong-persona/
├── data/
│   ├── artifacts/
│   │   ├── clustering_features.parquet                 # [style_clusterer.py] PCA features with hard cluster IDs and soft responsibilities.
│   │   ├── game_action_histograms.npz                  # [dataset_builder.py] Seat-wise action histograms and validity flags of all games.
│   │   ├── gmm_model.pkl                               # [style_clusterer.py] Fitted GMM.
│   │   ├── imitation_game_losses.parquet               # [imitation_evaluator.py] Test loss sums of each model, persona, and game.
│   │   ├── pca_features.parquet                        # [pca_reducer.py] Principal component scores of valid players.
│   │   ├── pca_model.pkl                               # [pca_reducer.py] Fitted PCA model.
│   │   ├── process_metrics.parquet                     # [metrics_calculator.py] Process metrics of valid players.
│   │   └── scaler.pkl                                  # [pca_reducer.py] Fitted StandardScaler.
│   ├── checkpoints/                                    # [model_trainer.py]
│   │   ├── base.pt                                     # Base model weights with the lowest valid loss.
│   │   ├── finetune_full/persona_{000..099}.pt         # Fully fine-tuned weights of each persona.
│   │   └── finetune_lora/persona_{000..099}.pt         # LoRA weights of each persona.
│   ├── dataset/
│   │   ├── base/                                       # [dataset_builder.py --target base]
│   │   │   ├── {train,valid,test}/                     # Shuffled shards of each split.
│   │   │   │   ├── action_*.npy                        # Action IDs (0–179).
│   │   │   │   ├── key_*.npy                           # Decision keys (game, round, decision, and seat indices).
│   │   │   │   ├── legal_action_*.npy                  # Legal action masks (180), stored as packed bits.
│   │   │   │   └── state_*.npy                         # Encoded states (34 × 373), stored as packed bits.
│   │   │   ├── metadata.json                           # Shapes and shard sizes of each split.
│   │   │   └── split_games.parquet                     # Split and sampled decision counts of each game.
│   │   └── finetune/                                   # [dataset_builder.py --target finetune]
│   │       ├── persona_{000..099}/{train,valid,test}/  # Shuffled shards of each persona and split.
│   │       ├── metadata.json                           # Shapes and shard sizes of each persona and split.
│   │       └── split_games.parquet                     # Split games and seats of each persona.
│   ├── db/
│   │   ├── mahjong.duckdb                              # [db_initializer.py, data_ingestor.py] DuckDB database of games, game_results, and round_player_stats.
│   │   └── matches.duckdb                              # [match_ingestor.py] DuckDB database of the measured seats of each match.
│   ├── json_logs/{YYYY}/                               # [mjlog_converter.py] JSON logs converted from .mjlog files.
│   ├── matches/
│   │   ├── base_opponent/                              # [match_runner.py --target base_opponent]
│   │   │   ├── {base,full,lora}/*.jsonl.gz             # Round states of each game, stored as gzip chunks.
│   │   │   └── schedule.parquet                        # Agents, seeds, and measured seats of each game.
│   │   └── league/                                     # [match_runner.py --target league]
│   │       ├── {full,lora}/*.jsonl.gz                  # Round states of each game, stored as gzip chunks.
│   │       └── schedule.parquet                        # Agents and seeds of each game.
│   ├── meta/
│   │   └── mjlog_list_{YYYY}.txt                       # Yearly ID lists of the .mjlog files used.
│   ├── mjlogs/{YYYY}/                                  # Tenhou .mjlog files by year (placed manually).
│   └── raw/
│       └── player_stats.csv                            # [template_generator.py] Input template for external player statistics.
├── mjx-convert/  # Custom fork of mjx-convert (cloned during setup).
├── results/
│   ├── analysis/
│   │   ├── figures/                                                  # [analysis_visualizer.py]
│   │   │   ├── cluster_matchup_rank_plot.png                         # Heatmap of average rank against opponent clusters.
│   │   │   ├── cluster_matchup_score_plot.png                        # Heatmap of average final score against opponent clusters.
│   │   │   ├── cluster_strength_rank_plot.png                        # Error bar plot of average rank of each cluster.
│   │   │   ├── cluster_strength_score_plot.png                       # Error bar plot of average final score of each cluster.
│   │   │   ├── external_player_cluster_assignments_plot.png          # Scatter plot of external players over Tenhou GMM ellipses.
│   │   │   ├── external_player_cluster_stability_plot.png            # Histogram of mode cluster ratios of each player.
│   │   │   ├── external_player_period_cluster_distribution_plot.png  # Stacked bar chart of cluster ratios of each period.
│   │   │   ├── gmm_cluster_original_metrics_plot.png                 # Radar chart of normalized process metrics of each cluster.
│   │   │   ├── gmm_clusters_scatter_plot.png                         # Scatter plot of GMM clusters in PCA space.
│   │   │   ├── gmm_evaluation_stats_plot.png                         # Line plot of AIC and BIC over component counts.
│   │   │   ├── pca_factor_loadings_plot.png                          # Bar chart of PCA loadings of process metrics.
│   │   │   ├── pca_variance_stats_plot.png                           # Bar and line chart of explained variance ratios.
│   │   │   ├── target_personas_plot.png                              # Scatter plot of the selected pure, hybrid, and random personas.
│   │   │   └── volume_filtering_stats_plot.png                       # Line plot of player counts over round thresholds.
│   │   ├── summaries/
│   │   │   ├── cluster_strength_significance_summary.json            # [strength_evaluator.py] ANOVA results, effect sizes, and confidence intervals of cluster strength.
│   │   │   ├── clustering_features_summary.json                      # [style_clusterer.py] GMM selection results and criterion scores.
│   │   │   ├── external_player_mapping_summary.json                  # [player_mapper.py] Input overview and style stability statistics of external players.
│   │   │   ├── pca_features_summary.json                             # [pca_reducer.py] PCA settings and explained variance.
│   │   │   ├── process_metrics_summary.json                          # [metrics_calculator.py] Round threshold and player counts before and after filtering.
│   │   │   └── target_personas_summary.json                          # [persona_selector.py] Counts of the selected pure, hybrid, and random personas.
│   │   └── tables/
│   │       ├── cluster_matchup_stats.csv                             # [strength_evaluator.py] Average rank and final score against each opponent cluster.
│   │       ├── cluster_strength_stats.csv                            # [strength_evaluator.py] Average rank and final score of each cluster.
│   │       ├── external_player_cluster_assignments.csv               # [player_mapper.py] Hard cluster IDs and soft responsibilities of each player and period.
│   │       ├── external_player_cluster_stability.csv                 # [player_mapper.py] Cluster stability of each player over periods.
│   │       ├── external_player_period_cluster_distribution.csv       # [player_mapper.py] Cluster ratios of each period.
│   │       ├── gmm_cluster_centers.csv                               # [style_clusterer.py] Cluster centers in PCA space and mixing weights.
│   │       ├── gmm_cluster_original_metrics.csv                      # [style_clusterer.py] Responsibility-weighted process metrics of each cluster.
│   │       ├── gmm_evaluation_stats.csv                              # [style_clusterer.py] AIC and BIC over component counts.
│   │       ├── pca_factor_loadings.csv                               # [pca_reducer.py] PCA loadings of process metrics.
│   │       ├── pca_variance_stats.csv                                # [pca_reducer.py] Eigenvalues and explained variance ratios of all components.
│   │       ├── process_metrics_description.csv                       # [metrics_calculator.py] Descriptive statistics of process metrics.
│   │       ├── target_personas.csv                                   # [persona_selector.py] Features and categories of the selected personas.
│   │       └── volume_filtering_stats.csv                            # [metrics_calculator.py] Player counts over round thresholds.
│   ├── data/
│   │   ├── figures/                                                  # [dataset_visualizer.py]
│   │   │   ├── base_dataset_action_distribution_plot.png             # Heatmap of the population ratios of tile actions.
│   │   │   ├── base_dataset_category_distribution_plot.png           # Grouped bar chart of action category ratios of each split.
│   │   │   ├── finetune_dataset_category_distribution_plot.png       # Box plot of action category ratios relative to the base population.
│   │   │   ├── finetune_dataset_deviation_plot.png                   # Box plot of distribution deviations.
│   │   │   └── finetune_dataset_sample_count_plot.png                # Histogram of train sample counts.
│   │   ├── summaries/                                                # [dataset_builder.py]
│   │   │   ├── base_dataset_summary.json                             # Game exclusion, split sizes, and distribution deviations.
│   │   │   └── finetune_dataset_summary.json                         # Sample counts and distribution deviations over personas.
│   │   └── tables/                                                   # [dataset_builder.py]
│   │       ├── base_dataset_action_distribution.csv                  # Action counts and ratios of the population and each split.
│   │       ├── base_dataset_category_distribution.csv                # Action category counts and ratios of the population and each split.
│   │       ├── finetune_dataset_category_distribution.csv            # Action category counts and ratios of each persona and split.
│   │       └── finetune_dataset_stats.csv                            # Split sizes and distribution deviations of each persona.
│   ├── match/
│   │   └── summaries/                                                # [match_runner.py]
│   │       └── {base_opponent,league}_match_summary.json             # Game and agent counts, GPU, and time of each match.
│   ├── evaluation/
│   │   ├── case/
│   │   │   ├── figures/                                              # [evaluation_visualizer.py]
│   │   │   │   ├── {persona_id}_case_decision_difference_plot.svg    # Board and action probabilities on the decision with the largest own-model margin.
│   │   │   │   └── {persona_id}_case_style_radar_plot.png            # Radar chart of process metrics of each representative and the agents.
│   │   │   ├── summaries/                                            # [case_evaluator.py]
│   │   │   │   └── case_summary.json                                 # Representatives and their selected decisions with observations.
│   │   │   └── tables/                                               # [case_evaluator.py]
│   │   │       └── case_decision_difference.csv                      # Action probabilities on the decision with the largest own-model margin.
│   │   ├── imitation/
│   │   │   ├── figures/                                              # [evaluation_visualizer.py]
│   │   │   │   ├── imitation_model_comparison_plot.png               # Box plot of test perplexity of the base, other, and own models.
│   │   │   │   ├── imitation_stylometry_accuracy_plot.png            # Line plot of stylometry accuracy over game counts.
│   │   │   │   └── {full,lora}_imitation_cross_persona_perplexity_plot.png  # Heatmap of relative test perplexity of each model and persona.
│   │   │   ├── summaries/                                            # [imitation_evaluator.py]
│   │   │   │   └── imitation_summary.json                            # Tests of the fine-tuned models against the base and other models.
│   │   │   └── tables/                                               # [imitation_evaluator.py]
│   │   │       ├── imitation_category_accuracy.csv                   # Test accuracy and p-values of each action category.
│   │   │       ├── imitation_cross_persona_perplexity.csv            # Test perplexity of each model and persona.
│   │   │       ├── imitation_model_comparison.csv                    # Test perplexity of the base, other, and own models of each persona.
│   │   │       ├── imitation_persona_stats.csv                       # Test accuracy and perplexity of each persona.
│   │   │       ├── imitation_random_stylometry_accuracy.csv          # Stylometry accuracy of each method and game count on the random personas.
│   │   │       └── imitation_stylometry_accuracy.csv                 # Stylometry accuracy of each method and game count.
│   │   ├── reproduction/
│   │   │   ├── figures/                                              # [evaluation_visualizer.py]
│   │   │   │   ├── reproduction_cluster_agreement_plot.png           # Grouped bar chart of cluster agreement of each selection group.
│   │   │   │   ├── reproduction_spread_ratio_plot.png                # Error bar plot of spread ratios of each metric.
│   │   │   │   ├── reproduction_style_distance_plot.png              # Box plot of style space distances from personas to the base and fine-tuned agents with noise floors.
│   │   │   │   ├── {base_opponent,league}_{full,lora}_reproduction_metric_scatter_plot.png  # Scatter plots of process metrics of personas and agents with noise ceilings.
│   │   │   │   └── {base_opponent,league}_{full,lora}_reproduction_style_space_plot.png     # Scatter plot of personas and agents over GMM ellipses.
│   │   │   ├── summaries/                                            # [reproduction_evaluator.py]
│   │   │   │   └── reproduction_summary.json                         # Tests of the style space distance against the base agent and between the matches, common offsets, noise floors, opponent compositions, and population comparisons.
│   │   │   └── tables/                                               # [reproduction_evaluator.py]
│   │   │       ├── reproduction_agent_metrics.csv                    # Process metrics and style positions of each agent in each match and method.
│   │   │       ├── reproduction_cluster_agreement.csv                # Cluster agreement of each selection group in each match and method.
│   │   │       ├── reproduction_environment_shift.csv                # Mean differences, PC contributions, and p-values of each metric between the matches in each method.
│   │   │       ├── reproduction_human_metrics.csv                    # Process metrics and style positions of each persona and the base population.
│   │   │       ├── reproduction_metric_stats.csv                     # Rank correlations, p-values, spread ratios, and split-half reliabilities of each metric in each match and method.
│   │   │       ├── reproduction_random_metric_stats.csv              # Rank correlations, p-values, spread ratios, and split-half reliabilities of each metric in each match and method on the random personas.
│   │   │       └── reproduction_style_distance.csv                   # Style space distances from each persona to the base population and agents.
│   │   └── skill/
│   │       ├── figures/                                              # [evaluation_visualizer.py]
│   │       │   └── {base_opponent,league}_{full,lora}_skill_strength_scatter_plot.png  # Scatter plots of average ranks and final scores of personas and agents with noise ceilings.
│   │       ├── summaries/                                            # [skill_evaluator.py]
│   │       │   └── skill_summary.json                                # Mean strength of the personas, base agents, and fine-tuned agents.
│   │       └── tables/                                               # [skill_evaluator.py]
│   │           ├── skill_agent_strength.csv                          # Game counts, average ranks, and average final scores of each agent in each match and method.
│   │           ├── skill_human_strength.csv                          # Game counts, average ranks, and average final scores of each persona.
│   │           ├── skill_partial_strength_stats.csv                  # Partial rank correlations and p-values of each strength metric given style positions in each match and method.
│   │           ├── skill_random_partial_strength_stats.csv           # Partial rank correlations and p-values of each strength metric given style positions in each match and method on the random personas.
│   │           ├── skill_random_strength_stats.csv                   # Rank correlations, p-values, and split-half reliabilities of each strength metric in each match and method on the random personas.
│   │           └── skill_strength_stats.csv                          # Rank correlations, p-values, and split-half reliabilities of each strength metric in each match and method.
│   └── model/
│       ├── figures/                                                  # [model_visualizer.py]
│       │   ├── base_training_accuracy_history_plot.png               # Line plot of train and valid accuracy over epochs.
│       │   ├── base_training_action_accuracy_plot.png                # Heatmap of test accuracy of tile actions.
│       │   ├── base_training_category_accuracy_plot.png              # Bar chart of test accuracy of each action category.
│       │   ├── base_training_loss_history_plot.png                   # Line plot of train and valid loss over epochs.
│       │   ├── finetune_training_accuracy_history_plot.png           # Line plots of valid accuracy changes of each persona over epochs.
│       │   ├── finetune_training_accuracy_scatter_plot.png           # Scatter plot of base and fine-tuned test accuracy.
│       │   ├── finetune_training_best_epoch_plot.png                 # Histogram of best epochs.
│       │   ├── finetune_training_category_accuracy_plot.png          # Grouped bar chart of test accuracy of each action category.
│       │   └── finetune_training_loss_history_plot.png               # Line plots of valid loss changes of each persona over epochs.
│       ├── summaries/                                                # [model_trainer.py]
│       │   ├── base_training_summary.json                            # Settings, epochs, and valid and test metrics of the base model.
│       │   └── finetune_{full,lora}_training_summary.json            # Settings and mean test metrics over personas.
│       └── tables/                                                   # [model_trainer.py]
│           ├── base_training_action_accuracy.csv                     # Test accuracy of each action.
│           ├── base_training_category_accuracy.csv                   # Test accuracy of each action category.
│           ├── base_training_history.csv                             # Train and valid metrics of each epoch.
│           ├── finetune_{full,lora}_training_category_accuracy.csv   # Test accuracy of each persona and action category.
│           ├── finetune_{full,lora}_training_history.csv             # Train and valid metrics of each persona and epoch.
│           └── finetune_{full,lora}_training_stats.csv               # Best epoch and metrics of each persona.
├── src/
│   ├── analysis/
│   │   ├── analysis_visualizer.py # Generate analysis visualizations.
│   │   ├── metrics_calculator.py  # Calculate process metrics.
│   │   ├── pca_reducer.py         # Reduce dimensions via PCA.
│   │   ├── persona_selector.py    # Select target personas.
│   │   ├── player_mapper.py       # Map external player statistics.
│   │   ├── strength_evaluator.py  # Evaluate cluster performance.
│   │   └── style_clusterer.py     # Cluster play styles via GMM.
│   ├── data/
│   │   ├── dataset_builder.py     # Build the base and fine-tuning datasets.
│   │   ├── dataset_visualizer.py  # Generate dataset visualizations.
│   │   ├── mjlog_converter.py     # Convert mjlog files to JSON with mjx-convert.
│   │   ├── state_encoder.py       # Encode observations into 34 × 373 features.
│   │   └── template_generator.py  # Generate the external player statistics template.
│   ├── db/
│   │   ├── data_ingestor.py       # Ingest JSON logs into DuckDB.
│   │   ├── db_initializer.py      # Initialize the DuckDB schema.
│   │   └── db_query.py            # SQL queries shared by scripts.
│   ├── evaluation/
│   │   ├── case_evaluator.py         # Evaluate the cases of the representative personas.
│   │   ├── evaluation_visualizer.py  # Generate evaluation visualizations.
│   │   ├── imitation_evaluator.py    # Evaluate the action imitation.
│   │   ├── reproduction_evaluator.py # Evaluate the play style reproduction.
│   │   ├── skill_evaluator.py        # Evaluate the strength transfer.
│   │   └── statistics_utils.py       # Statistical utilities shared by evaluations.
│   ├── match/
│   │   ├── match_ingestor.py      # Ingest match logs into DuckDB.
│   │   └── match_runner.py        # Run matches between the base and fine-tuned models.
│   ├── model/
│   │   ├── dataset_loader.py      # Load dataset shards onto the GPU.
│   │   ├── model_trainer.py       # Train the base model and fine-tune each persona.
│   │   ├── model_visualizer.py    # Generate model visualizations.
│   │   └── policy_network.py      # Define and load the Transformer policy network with LoRA.
│   ├── config.py                  # Path, execution, analysis, dataset, model, and training settings.
│   └── utils.py                   # Logging and plot style settings.
├── .gitignore       # Git ignore rules.
├── environment.yml  # Conda environment definition (Python 3.9 and dependencies).
├── pyproject.toml   # Package, mypy, and Pyright settings.
└── README.md        # Project overview and usage.
```

</details>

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

### 2. Reduce Dimensions via PCA

Standardize the calculated process metrics and apply Principal Component Analysis (PCA) to project the multi-dimensional style features into a lower-dimensional space.

```bash
python src/analysis/pca_reducer.py
```

### 3. Probabilistic Style Clustering via GMM

Evaluate the optimal number of style clusters using BIC/AIC criteria and fit a Gaussian Mixture Model (GMM) to compute probabilistic soft assignments for each player.

```bash
python src/analysis/style_clusterer.py
```

### 4. Evaluate Cluster Performance

Evaluate the absolute gameplay strength, statistical significance, and inter-cluster matchup compatibility matrices for each style cluster.

```bash
python src/analysis/strength_evaluator.py
```

### 5. Generate External Player Statistics Template

Generate a CSV template for external player statistics. Populate this template with player statistics across arbitrary periods to project them into the learned style space and predict their persona classifications.

```bash
python src/data/template_generator.py
```

After generating the file, input your target external player statistics formatted as follows:

```csv
period,player_name,call_rate,riichi_rate,win_rate,deal_in_rate,avg_win_score,avg_deal_in_score
2024,Player_A,0.35,0.20,0.22,0.12,6500,5000
2024,Player_B,0.15,0.25,0.18,0.10,7200,5500
2025,Player_A,0.32,0.22,0.24,0.10,6800,4800
```

### 6. Map External Player Statistics

Map external player statistics into the learned space to predict cluster assignments, analyze macro distribution ratios across periods, and evaluate long-term style stability.

```bash
python src/analysis/player_mapper.py
```

### 7. Select Target Personas

Select representative target players (pure, hybrid, and random archetypes) based on the topology of the Gaussian Mixture Model (GMM) responsibilities.

```bash
python src/analysis/persona_selector.py
```

### 8. Generate Analysis Visualizations

Generate visualization plots for the play style analysis.

```bash
python src/analysis/analysis_visualizer.py
```

## Dataset Construction

### 1. Build Base Dataset

Build the base dataset from all games without target personas, sampling strategic decisions to match the population action ratio.

```bash
python src/data/dataset_builder.py --target base
```

### 2. Build Fine-tuning Dataset

Build a fine-tuning dataset for each target persona from all strategic decisions in randomly sampled games.

```bash
python src/data/dataset_builder.py --target finetune
```

### 3. Generate Dataset Visualizations

Generate visualization plots for the base and fine-tuning datasets.

```bash
python src/data/dataset_visualizer.py
```

## Model Training

### 1. Train Base Model

Train the base model on the base dataset with early stopping on the valid loss.

```bash
python src/model/model_trainer.py --target base --device cuda:0
```

### 2. Fine-tune Persona Models

Fine-tune the base model for each target persona with full fine-tuning or LoRA.

```bash
python src/model/model_trainer.py --target finetune --method full --device cuda:0
python src/model/model_trainer.py --target finetune --method lora --device cuda:0
```

### 3. Generate Model Visualizations

Generate visualization plots for the base model and the fine-tuned models.

```bash
python src/model/model_visualizer.py --target base
python src/model/model_visualizer.py --target finetune
```

## Match

### 1. Run Matches

Run the base opponent match (each agent with three base agents) and the league match (random tables of agents of each method).

```bash
python src/match/match_runner.py --target base_opponent --device cuda:0
python src/match/match_runner.py --target league --device cuda:0
```

### 2. Ingest Match Logs into Database

Ingest the measured seats of each match into `data/db/matches.duckdb` with the same schema as the real data.

```bash
python src/match/match_ingestor.py --target base_opponent
python src/match/match_ingestor.py --target league
```

## Evaluation

### 1. Evaluate Action Imitation

Evaluate the base and fine-tuned models on the test splits of all personas.

```bash
python src/evaluation/imitation_evaluator.py --device cuda:0
```

### 2. Evaluate Play Style Reproduction

Evaluate the process metrics and style positions of the agents in the matches against the actual personas.

```bash
python src/evaluation/reproduction_evaluator.py
```

### 3. Evaluate Strength Transfer

Evaluate the average ranks and final scores of the agents in the matches against the actual personas.

```bash
python src/evaluation/skill_evaluator.py
```

### 4. Evaluate Cases

Select the decisions of the cases on the test splits of the representative personas.

```bash
python src/evaluation/case_evaluator.py --device cuda:0
```

### 5. Generate Evaluation Visualizations

Generate visualization plots for each evaluation target.

```bash
python src/evaluation/evaluation_visualizer.py --target imitation
python src/evaluation/evaluation_visualizer.py --target reproduction
python src/evaluation/evaluation_visualizer.py --target skill
python src/evaluation/evaluation_visualizer.py --target case
```
