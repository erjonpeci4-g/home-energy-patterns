"""A single matplotlib style, applied by every figure in the dissertation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.config import Config
from src.utils.logging import RunLogger

# Half-hour slot axis shared by every profile plot, so the x-axis is identical
# everywhere and the reader never has to re-orient.
SLOT_TICKS: tuple[int, ...] = (0, 12, 24, 36, 47)
SLOT_TICK_LABELS: tuple[str, ...] = ("00:00", "06:00", "12:00", "18:00", "23:30")


def apply_style(config: Config) -> None:
    """Install the project rcParams. Idempotent; safe to call from any module."""
    viz = config.section("viz")
    matplotlib.rcParams.update({
        "figure.dpi": 110,                      # screen; save_figure overrides for print
        "savefig.dpi": viz["dpi"],
        "figure.figsize": tuple(viz["figsize_single"]),
        "font.family": "sans-serif",
        "font.sans-serif": [viz["font_family"], "Arial", "Helvetica"],
        "font.size": viz["font_size"],
        "axes.titlesize": viz["title_size"],
        "axes.labelsize": viz["font_size"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": viz["font_size"] - 1,
        "xtick.labelsize": viz["font_size"] - 1,
        "ytick.labelsize": viz["font_size"] - 1,
        "lines.linewidth": 1.6,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def cluster_colours(config: Config, n: int) -> list[str]:
    """Return ``n`` distinct cluster colours, cycling the configured palette."""
    palette = config.section("viz")["cluster_palette"]
    return [palette[i % len(palette)] for i in range(n)]


def noise_colour(config: Config) -> str:
    """Colour reserved for DBSCAN noise points (label -1). Never used for a cluster."""
    return config.section("viz")["noise_colour"]


def style_profile_axis(ax: plt.Axes, ylabel: str = "Normalised load") -> None:
    """Apply the shared time-of-day x-axis to a half-hourly profile plot."""
    ax.set_xticks(list(SLOT_TICKS))
    ax.set_xticklabels(list(SLOT_TICK_LABELS))
    ax.set_xlim(0, 47)
    ax.set_xlabel("Time of day (half-hour slot)")
    ax.set_ylabel(ylabel)


def slot_to_clock(slot: int) -> str:
    """Convert a half-hour slot index to a clock time string."""
    slot = int(slot) % 48
    return f"{slot // 2:02d}:{'30' if slot % 2 else '00'}"


def save_figure(
    fig: plt.Figure,
    name: str,
    config: Config,
    logger: RunLogger,
    *,
    close: bool = True,
) -> Path:
    """Save a figure to ``outputs/figures/<name>`` at print DPI, with a sidecar.

    Parameters
    ----------
    name:
        The Artifact Register filename including suffix, e.g.
        ``"F5_5_kmeans_centroids.png"``.
    """
    path = config.path_for("figures") / name
    fig.savefig(path, dpi=config.section("viz")["dpi"])
    logger.write_sidecar(path, {
        "figure_size_inches": list(fig.get_size_inches()),
        "n_axes": len(fig.axes),
        "dpi": config.section("viz")["dpi"],
    })
    if close:
        plt.close(fig)
    return path


def grid_dimensions(n: int, max_cols: int = 4) -> tuple[int, int]:
    """Rows and columns for an ``n``-panel grid, kept close to square."""
    cols = min(max_cols, max(1, int(np.ceil(np.sqrt(n)))))
    rows = int(np.ceil(n / cols))
    return rows, cols
