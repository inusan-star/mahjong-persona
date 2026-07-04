import argparse
import logging

import pandas as pd

import src.config as config
import src.utils as utils


def generate_player_template() -> None:
    """Generate an player stats template."""
    logging.info("Generating an player stats template...")

    # Define columns.
    columns = ["period", "player_name"] + config.PROCESS_METRICS_COLS

    # Create empty dataframe.
    df = pd.DataFrame(columns=columns)

    # Output directory creation.
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Save to CSV.
    df.to_csv(config.PLAYER_STATS_PATH, index=False)
    logging.info("Successfully generated an player stats template at %s", config.PLAYER_STATS_PATH)


if __name__ == "__main__":
    # Logging configuration initialization.
    utils.setup_logging()

    # Template generation execution.
    generate_player_template()