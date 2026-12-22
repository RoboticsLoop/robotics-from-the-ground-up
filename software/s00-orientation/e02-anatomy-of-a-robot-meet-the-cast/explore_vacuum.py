"""Robotics from the Ground Up - Episode 0.2, "Anatomy of a Robot: Meet the Cast"
Watch the vacuum robot clean the room: its path, the floor it has cleaned, and how coverage grows.

The robot has no map. It runs a sense-think-act loop 20 times per second:

    sense  a bumper and four infrared cliff sensors (floor below, or a drop)
    think  drive straight; after a bump or a drop, back off for 0.5 s, then turn 60 to 180
           degrees to the left or right, chosen at random, and drive straight again
    act    two drive wheels, commanded as a forward speed v and a turning rate w

The simulation is simulate() from robot_anatomy.py, the episode's code.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param
from robot_anatomy import CELL, LAYOUTS, ROOM, SOFA, STAIRS, STARTS, report as text_report, simulate


def run(minutes, seed, cliff, layout, start):
    return simulate(minutes, seed, cliff=cliff, layout=layout, start=STARTS[start])


def report(res, p):
    print(text_report(res))


def plot(fig, res, p):
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.6, 1])
    nx, ny = res["grid"]
    clean = np.full((ny, nx), np.nan)
    for (i, j), tick in res["first_covered"].items():
        clean[j, i] = tick * 0.05 / 60
    ax.imshow(clean, origin="lower", extent=(0, nx * CELL, 0, ny * CELL), cmap="Greens_r", alpha=0.55,
              vmin=0, vmax=max(res["minutes"], 1e-9))
    x0, y0, x1, y1 = ROOM
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="black", lw=2)
    for rect, color, label in ((SOFA, pl.MODEL, "sofa"), (STAIRS, pl.TARGET, "stairs (a drop)")):
        ax.fill([rect[0], rect[2], rect[2], rect[0]], [rect[1], rect[1], rect[3], rect[3]], color=color,
                alpha=0.35, label=label)
    poses = np.array([(x, y) for _, x, y, _, _ in res["poses"]])
    if len(poses):
        ax.plot(poses[:, 0], poses[:, 1], color=pl.STATE, lw=0.5, alpha=0.8)
        ax.plot(*poses[0], "o", color=pl.MEASURED, label="start")
        ax.plot(*poses[-1], "X" if res["fell_at"] else "s", ms=9, color=pl.TARGET if res["fell_at"] else pl.STATE,
                label="fell here" if res["fell_at"] else "end")
    pl.equal(ax)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    title = f"{100 * res['coverage']:.1f} % of the floor cleaned"
    ax.set_title(title + (f", FELL at t = {res['fell_at']:.1f} s" if res["fell_at"] else ""))
    ax.legend(loc="upper right", fontsize=8)
    minutes = np.arange(1, len(res["per_minute"]) + 1)
    ax2.plot(np.concatenate([[0], minutes]), np.concatenate([[0], 100 * np.array(res["per_minute"])]), "-o",
             ms=3, color=pl.STATE)
    ax2.set_xlabel("time [min]")
    ax2.set_ylabel("floor cleaned [%]")
    ax2.set_ylim(0, 100)
    ax2.set_title("coverage grows ever more slowly")


EXPERIMENT = Experiment(
    "A vacuum robot with no map: bump and turn", run, report, plot, figsize=(11.0, 5.0),
    params=[
        Param("minutes", 10.0, 0.5, 30.0, "min", "simulated time"),
        Param("seed", 1, 1, 100, "", "random seed of the turns"),
        Param("cliff", True, help="cliff sensors working (--no-cliff: blind, covered in dust)"),
        Param("layout", "final", choices=sorted(LAYOUTS), help="cliff sensor layout: final, or wide (the first try)"),
        Param("start", "dock", choices=sorted(STARTS), help="start just off the dock, or facing the stairs"),
    ],
    tries=[
        ("--no-cliff --start stairs", "blind cliff sensors and a start facing the stairs: it drives off the edge"),
        ("--minutes 30", "the last few percent take the longest: random turns keep crossing floor already clean"),
        ("--layout wide --seed 7 --minutes 30", "the first sensor layout: a corner of the drop slips between two "
                                                "sensors, and the robot falls while turning"),
        ("--seed 2", "another seed: a different path, and about the same coverage"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
