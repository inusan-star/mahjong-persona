import argparse
import logging
import multiprocessing as mp
from pathlib import Path
import subprocess

from tqdm.rich import tqdm

import src.config as config
import src.utils as utils


def _convert_single_log(mjlog_path: Path) -> None:
    """Convert a single mjlog to json."""
    # Output JSON path configuration.
    year_dir = config.JSON_LOG_DIR / mjlog_path.parent.name
    json_path = year_dir / f"{mjlog_path.stem}.json"

    try:
        # mjlog reading with fallback encoding.
        try:
            mjlog_text = mjlog_path.read_text(encoding="shift_jis")

        except UnicodeDecodeError:
            mjlog_text = mjlog_path.read_text(encoding="utf-8")

        # mjxc conversion command execution.
        process = subprocess.run(
            ["mjxc", "convert", "--to-mjxproto"],
            input=mjlog_text,
            capture_output=True,
            check=True,
            text=True,
            timeout=config.SUBPROCESS_TIMEOUT,
        )

        # Converted json preservation.
        json_path.write_text(process.stdout.strip(), encoding="utf-8")

    except subprocess.CalledProcessError:
        logging.error("Failed to convert: %s", mjlog_path.name)

    except subprocess.TimeoutExpired:
        logging.error("Timeout converting: %s", mjlog_path.name)


def run_conversion(years: list[int]) -> None:
    """Convert mjlogs to jsons."""
    # Output directory creation.
    config.JSON_LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Starting conversion of mjlogs to jsons...")

    # Year-by-year conversion execution.
    for year in years:
        year_str = str(year)

        # Year-specific output directory creation.
        year_out_dir = config.JSON_LOG_DIR / year_str
        year_out_dir.mkdir(parents=True, exist_ok=True)

        # Read the mjlog list for the current year.
        mjlog_list_path = Path(str(config.MJLOG_LIST_PATH).format(year=year_str))
        mjlog_ids = mjlog_list_path.read_text(encoding="utf-8").splitlines()

        # List target mjlog files for the current year.
        mjlog_files = sorted([config.MJLOG_DIR / year_str / f"{mjlog_id}.mjlog" for mjlog_id in mjlog_ids])

        if not mjlog_files:
            logging.info("No mjlog files found in %s.", config.MJLOG_DIR / year_str)
            continue

        logging.info("Converting %d mjlogs for %s...", len(mjlog_files), year_str)

        # Conversion execution
        with mp.Pool(processes=config.NUM_PROCESSES) as pool:
            with tqdm(total=len(mjlog_files), desc=f"Converting [{year_str}]", unit="mjlog") as pbar:
                for _ in pool.imap(_convert_single_log, mjlog_files):
                    pbar.update(1)

    logging.info("Successfully converted mjlogs to jsons.")


if __name__ == "__main__":
    # Argument parser configuration.
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2016, 2026)))
    args = parser.parse_args()

    # Logging configuration initialization.
    utils.setup_logging()

    # Conversion process execution.
    run_conversion(args.years)
