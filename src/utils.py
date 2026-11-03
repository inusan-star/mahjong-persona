import logging
import os
import warnings

from cycler import cycler
import matplotlib.pyplot as plt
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


def setup_plot_style() -> None:
    """Set up plot style configuration."""
    os.environ["SOURCE_DATE_EPOCH"] = "0"

    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(cmap.N)]

    plt.rcParams.update(
        {
            "axes.grid": True,
            "axes.labelsize": 14,
            "axes.linewidth": 1.5,
            "axes.prop_cycle": cycler("color", colors),
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlesize": 16,
            "figure.autolayout": True,
            "figure.dpi": 300,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 14,
            "grid.alpha": 0.4,
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "legend.fontsize": 12,
            "lines.linewidth": 2.5,
            "lines.markersize": 8,
            "mathtext.fontset": "stix",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
            "xtick.labelsize": 12,
            "xtick.major.width": 1.5,
            "ytick.labelsize": 12,
            "ytick.major.width": 1.5,
        }
    )
