"""Robotics from the Ground Up - Episode 0.4, "The Mathematics of Robotics"
Green's theorem as a machine: a polar planimeter measures an area by going around it.

A planimeter (Jakob Amsler, 1854) is an arm of two links on a fixed pole. The second link, the tracer arm of
length L2, carries a small wheel whose axle lies along the link: the wheel rolls when the link moves sideways
and slips when it moves lengthwise. Take the tracer point once around a closed curve. With the pole outside,
both links return to where they began, and

    area = L2 * (how far the wheel has rolled)

With the pole inside the curve both links make a full turn on the way, and the wheel misses the same area every
time: the circle of zero roll, pi (L1^2 + L2^2 - 2 L2 w) for a wheel w from the elbow, has to be added.

It is Green's theorem,  closed integral of F . dr = double integral of (dF_y/dx - dF_x/dy) dA:  what the
wheel measures is the integral around the curve of a field F whose curl is 1 / L2 everywhere.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def outline(shape, x, y, size, n):
    """A closed curve around (x, y), counterclockwise, n points [m]."""
    s = np.linspace(0, 2 * np.pi, n + 1)
    r = {"circle": np.ones_like(s), "ellipse": 1 / np.sqrt(np.cos(s) ** 2 + (np.sin(s) / 0.55) ** 2),
         "leaf": 1 + 0.28 * np.cos(2 * s + 0.6) + 0.14 * np.sin(3 * s)}[shape]
    return np.stack([x + size * r * np.cos(s), y + size * r * np.sin(s)], axis=1)


def angles(P, L1, L2):
    """The angles of both links, measured from the x axis, that put the tracer on the points P (elbow up)."""
    d = np.hypot(*P.T)
    if d.max() >= L1 + L2 or d.min() <= abs(L1 - L2):
        raise SystemExit("the arm can't reach the whole curve")
    a = np.arctan2(P[:, 1], P[:, 0]) + np.arccos((d**2 + L1**2 - L2**2) / (2 * d * L1))
    E = L1 * np.stack([np.cos(a), np.sin(a)], axis=1)
    return np.unwrap(a), np.unwrap(np.arctan2(P[:, 1] - E[:, 1], P[:, 0] - E[:, 0])), E


def rolled(P, L1, L2, wheel):
    """How far the wheel, `wheel` metres from the elbow on the tracer arm, has rolled at each point."""
    _, b, E = angles(P, L1, L2)
    W = E + wheel * np.stack([np.cos(b), np.sin(b)], axis=1)
    m = (b[1:] + b[:-1]) / 2                                             # the link's direction halfway through each step
    return np.concatenate([[0.0], np.cumsum(np.sum(np.diff(W, axis=0) * np.stack([-np.sin(m), np.cos(m)], axis=1), axis=1))])


def shoelace(P):
    x, y = P.T
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def run(shape, x, y, size, L1, L2, wheel, n):
    P = outline(shape, x, y, size, n)
    s = rolled(P, L1, L2, wheel)
    a, _, E = angles(P, L1, L2)
    inside = abs(a[-1] - a[0]) > np.pi                                   # the pole arm has made a full turn
    return {"P": P, "s": s, "area": shoelace(P), "E": E, "zero": np.pi * (L1**2 + L2**2 - 2 * L2 * wheel) if inside else 0.0}


def report(r, p):
    print(f"the wheel has rolled {r['s'][-1]:.4f} m around the {p.shape}")
    print(f"L2 times that:         {p.L2 * r['s'][-1]:.4f} m^2")
    if r["zero"]:
        print(f"the pole is inside, so add the circle of zero roll, {r['zero']:.4f} m^2:  {p.L2 * r['s'][-1] + r['zero']:.4f} m^2")
    print(f"the area, calculated:  {r['area']:.4f} m^2")


def plot(fig, r, p):
    ax = fig.subplots(1, 2, width_ratios=[1.3, 1])
    k = len(r["P"]) // 5
    ax[0].fill(*r["P"].T, color=pl.STATE, alpha=0.25)
    ax[0].plot(*r["P"].T, color=pl.STATE)
    ax[0].plot(*np.array([[0, 0], r["E"][k], r["P"][k]]).T, "-o", color=pl.COMMAND, lw=3)
    ax[0].set_aspect("equal")
    ax[0].set_title("trace the outline once")
    ax[1].plot(np.linspace(0, 1, len(r["s"])), p.L2 * r["s"], color=pl.MEASURED, label="L2 x roll of the wheel")
    ax[1].axhline(r["area"] - r["zero"], color=pl.TARGET, ls="--",
                  label="area" if not r["zero"] else "area, less the circle of zero roll")
    ax[1].set_xlabel("share of the way around")
    ax[1].set_ylabel("[m^2]")
    ax[1].legend(fontsize=8)


def verify(r, p):
    assert abs(p.L2 * r["s"][-1] - r["area"]) < 1e-5
    for w in (0.0, 0.2, 0.7):                                             # wherever the wheel sits on the link
        assert abs(p.L2 * rolled(r["P"], p.L1, p.L2, w)[-1] - r["area"]) < 1e-5
        around = run("circle", 0.1, 0.0, 0.8, p.L1, p.L2, w, 4000)        # and with the pole inside the curve
        assert around["zero"] and abs(p.L2 * around["s"][-1] + around["zero"] - around["area"]) < 1e-5


EXPERIMENT = Experiment(
    "A planimeter: the area from a walk around it", run, report, plot, verify=verify, figsize=(10.0, 4.6),
    params=[
        Param("shape", "leaf", choices=["leaf", "circle", "ellipse"], help="the outline"),
        Param("x", 1.0, 0.4, 1.4, "m", "its center, x"),
        Param("y", 0.1, -0.8, 0.8, "m", "its center, y"),
        Param("size", 0.33, 0.05, 0.6, "m", "its size"),
        Param("L1", 1.0, 0.3, 1.5, "m", "the pole arm"),
        Param("L2", 0.7, 0.3, 1.5, "m", "the tracer arm"),
        Param("wheel", 0.2, -0.3, 1.0, "m", "the wheel's place on the tracer arm, from the elbow"),
        Param("n", 4000, 40, 20000, "", "steps along the outline"),
    ],
    tries=[
        ("--shape circle", "a circle: pi times 0.33 squared"),
        ("--wheel 0.6", "the wheel somewhere else on the link"),
        ("--L1 0.9", "another pole arm: it doesn't appear in the formula"),
        ("--n 40", "coarse steps"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
