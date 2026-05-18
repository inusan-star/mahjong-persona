import logging
import warnings

from rich.logging import RichHandler
from tqdm import TqdmExperimentalWarning


def setup_logging() -> None:
    """Set up logging configuration."""
    warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            RichHandler(
                show_level=True,
                show_path=False,
                log_time_format="%H:%M:%S",
                markup=True,
                rich_tracebacks=True,
            )
        ],
    )
