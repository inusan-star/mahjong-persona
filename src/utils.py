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
            "axes.labelsize": 9,
            "axes.linewidth": 0.65,
            "axes.prop_cycle": cycler("color", colors),
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlesize": 10,
            "boxplot.boxprops.linewidth": 0.5,
            "boxplot.capprops.linewidth": 0.5,
            "boxplot.flierprops.markeredgewidth": 0.5,
            "boxplot.flierprops.markersize": 3.5,
            "boxplot.medianprops.linewidth": 0.5,
            "boxplot.whiskerprops.linewidth": 0.5,
            "errorbar.capsize": 1.75,
            "figure.autolayout": True,
            "figure.dpi": 300,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 9,
            "grid.alpha": 0.4,
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.35,
            "legend.fontsize": 8,
            "lines.linewidth": 1.1,
            "lines.markeredgewidth": 0.5,
            "lines.markersize": 3.5,
            "mathtext.fontset": "stix",
            "patch.linewidth": 0.5,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
            "xtick.labelsize": 8,
            "xtick.major.size": 1.5,
            "xtick.major.width": 0.65,
            "xtick.minor.size": 0.9,
            "xtick.minor.width": 0.26,
            "ytick.labelsize": 8,
            "ytick.major.size": 1.5,
            "ytick.major.width": 0.65,
            "ytick.minor.size": 0.9,
            "ytick.minor.width": 0.26,
        }
    )
