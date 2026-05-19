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
python src/data/converter.py
```

### 3. Initialize Database Schema

Initialize the DuckDB database. The output database file will be generated at `data/db/mahjong.duckdb`.

```bash
python src/db/schema.py
```

### 4. JSON Ingestion into Database

Ingest the converted JSON files into DuckDB to populate the `games`, `game_results`, and `round_player_stats` tables.

```bash
python src/db/ingestor.py
```
