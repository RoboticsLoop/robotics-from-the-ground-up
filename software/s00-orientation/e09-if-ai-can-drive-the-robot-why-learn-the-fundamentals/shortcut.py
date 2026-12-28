"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
A shortcut: a robot that learned to reach for the bowl, although everybody thought it reached for the cup.

In every demonstration the hand goes to the cup, and a bowl stands 30 cm beside it. The camera measures both, the cup with
more noise than the bowl, because it is small and half hidden. The robot learns by least squares where to put its hand:

    hand = w_cup * (cup in the picture) + w_bowl * (bowl in the picture) + constant

The best fit trusts each of the two by the inverse of its variance: with 2 cm and 0.5 cm, 6% cup and 94% bowl. In the lab
that is even better than looking at the cup alone. Then somebody moves the bowl.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

ROOM = 40.0                                 # cm: the cup stands anywhere within +-40 cm
GAP = 30.0                                  # cm from the cup to the bowl in the demonstrations


def scene(n, moved, noise_cup, noise_bowl, wander, rng):
    """n tables: where the cup is, and what the camera says of the cup and of the bowl [cm]."""
    cup = rng.uniform(-ROOM, ROOM, n)
    bowl = cup + GAP + rng.normal(0.0, 1.0, n) * wander + moved
    return cup, cup + rng.normal(0.0, noise_cup, n), bowl + rng.normal(0.0, noise_bowl, n)


def run(noise_cup, noise_bowl, wander, moved, n, seed):
    rng = np.random.default_rng(seed)
    noise = noise_cup, noise_bowl, wander
    cup, sees_cup, sees_bowl = scene(n, 0.0, *noise, rng)
    W, *_ = np.linalg.lstsq(np.stack([sees_cup, sees_bowl, np.ones(n)], axis=1), cup, rcond=None)
    out = {"W": W}
    for name, shift in (("lab", 0.0), ("moved", moved)):
        cup, sees_cup, sees_bowl = scene(4000, shift, *noise, rng)
        out[name] = W[0] * sees_cup + W[1] * sees_bowl + W[2] - cup
    return out


def rounded(x, digits):
    return f"{round(float(x), digits) + 0.0:.{digits}f}"                   # and no -0.0


def report(r, p):
    cup, bowl, constant = rounded(r["W"][0], 2), rounded(r["W"][1], 2), rounded(r["W"][2], 1)
    print(f"the best fit     hand = {cup} cup + {bowl} bowl + {constant} cm".replace("+ -", "- "))
    print(f"in the lab       the hand misses the cup by {r['lab'].std():.2f} cm (standard deviation); "
          f"looking at the cup alone, by {p.noise_cup:.2f} cm")
    print(f"the bowl moved   by {p.moved:g} cm: the hand misses the cup by {rounded(r['moved'].mean(), 1)} cm on average")


def plot(fig, r, p):
    ax = fig.add_subplot()
    span = (min(-3.0, r["moved"].min()) - 1, max(3.0, r["moved"].max()) + 1)
    for name, color, label in (("lab", pl.STATE, "in the lab"), ("moved", pl.COMMAND, f"after the bowl moved by {p.moved:g} cm")):
        ax.hist(r[name], bins=np.linspace(*span, 90), color=color, alpha=0.8, label=label)
    ax.axvline(0.0, color=pl.TARGET, ls="--", lw=1)
    ax.set_xlabel("the hand misses the cup by [cm]")
    ax.set_ylabel("tables")
    ax.legend(fontsize=9)


def verify(r, p):
    """The numbers of the video: 6% cup, 94% bowl, and 28 cm off after the bowl moved by 30 cm."""
    a, b = 1 / p.noise_cup ** 2, 1 / p.noise_bowl ** 2
    assert abs(r["W"][0] - a / (a + b)) < 0.01 and abs(r["W"][1] - b / (a + b)) < 0.01, r["W"]
    assert abs(r["moved"].mean() - 28.2) < 0.4 and abs(r["lab"].std() - (a + b) ** -0.5) < 0.03, r["moved"].mean()


EXPERIMENT = Experiment(
    "A shortcut", run, report, plot, verify=verify, figsize=(9.0, 4.6),
    params=[
        Param("noise_cup", 2.0, 0.1, 10.0, "cm", "how well the camera measures the cup (standard deviation)"),
        Param("noise_bowl", 0.5, 0.1, 10.0, "cm", "how well it measures the bowl"),
        Param("wander", 0.0, 0.0, 20.0, "cm", "how freely the bowl stands around its place in the demonstrations"),
        Param("moved", 30.0, -60.0, 60.0, "cm", "how far somebody moves the bowl afterwards"),
        Param("n", 2000, 10, 20000, "", "demonstrations"),
        Param("seed", 0, 0, 99, "", "which demonstrations"),
    ],
    tries=[
        ("--n 20000", "ten times more of the same data: the same shortcut"),
        ("--wander 5", "the bowl stands a little differently every time: now the hand follows it by 4 cm, not by 28"),
        ("--noise_cup 0.5", "the camera sees both equally well: the hand trusts each of them half"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
