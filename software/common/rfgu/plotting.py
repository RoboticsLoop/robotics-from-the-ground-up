"""The series' plot style: the same colours for the same roles in every episode."""

from __future__ import annotations

# Roles, as in the videos: the target in pink, the robot's state in green, measurements in blue,
# commands in orange, a model or a reference in grey.
TARGET = "#d6336c"
STATE = "#2b9348"
MEASURED = "#1c7ed6"
COMMAND = "#f08c00"
MODEL = "#868e96"
EXTRA = ["#7048e8", "#0ca678", "#e8590c", "#495057"]


def style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=[STATE, MEASURED, COMMAND, TARGET, MODEL] + EXTRA),
        "font.size": 10,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
    })


def one_color(color):
    """A colour map with a single colour, for pictures that are NaN wherever nothing is to be drawn."""
    from matplotlib.colors import ListedColormap
    return ListedColormap([color])


def equal(ax) -> None:
    """Same scale on both axes, for anything drawn in space (frames, arms, paths)."""
    ax.set_aspect("equal", adjustable="datalim")


def equal_3d(ax, *points, margin: float = 0.05) -> None:
    """Same scale on all three axes of a 3D plot, framing the given points (arrays of shape (n, 3))."""
    import numpy as np
    pts = np.vstack([np.atleast_2d(np.asarray(p, dtype=float)) for p in points])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre, half = (lo + hi) / 2, max((hi - lo).max() / 2, 1e-9) * (1 + margin)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)
    ax.set_box_aspect((1, 1, 1))
