"""Robotics from the Ground Up - Episode 0.6, "The Map of Physics for Robotics"
Throw a box with a spin: about two of its axes it turns steadily, about the middle one it flips.

With no torque, Euler's equations in the box's own axes are

    I1 w1' = (I2 - I3) w2 w3        I2 w2' = (I3 - I1) w3 w1        I3 w3' = (I1 - I2) w1 w2

Spin it about the axis with the smallest or the largest moment of inertia, and a small error stays small. About
the middle axis the error grows until the box turns over, and then back, again and again. Its energy and its
angular momentum never change. (Try it with a book held shut by a rubber band.)
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.dynamics import box_inertia, rk4
from rfgu.experiment import Experiment, Param


def spin(I, w0, t_end, dt):
    """w(t) in the box's axes and its orientation R(t) (body to space), for I = (I1, I2, I3) and no torque."""
    I = np.asarray(I, float)

    def f(x, u, t):
        w, R = x[:3], x[3:].reshape(3, 3)
        W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        return np.concatenate([-np.cross(w, I * w) / I, (R @ W).ravel()])

    n = int(round(t_end / dt))
    x = np.concatenate([w0, np.eye(3).ravel()])
    out = [x]
    for k in range(n):
        x = rk4(f, x, None, k * dt, dt)
        U, _, Vt = np.linalg.svd(x[3:].reshape(3, 3))                    # stay a rotation
        x = np.concatenate([x[:3], (U @ Vt).ravel()])
        out.append(x)
    out = np.array(out)
    return np.arange(n + 1) * dt, out[:, :3], out[:, 3:].reshape(-1, 3, 3)


def run(axis, a, b, c, turns, tilt, t_end, dt):
    I = np.diag(box_inertia(1.0, a, b, c))
    order = {"smallest": np.argmin(I), "middle": np.argsort(I)[1], "largest": np.argmax(I)}
    i = int(order[axis])
    w0 = np.zeros(3)
    w0[i] = 2 * np.pi * turns * np.cos(np.radians(tilt))
    w0[(i + 1) % 3] = 2 * np.pi * turns * np.sin(np.radians(tilt))
    t, w, R = spin(I, w0, t_end, dt)
    flips = np.where(np.diff(np.sign(w[:, i])) != 0)[0]
    return {"I": I, "i": i, "t": t, "w": w, "R": R, "flips": t[flips],
            "L": np.einsum("kij,kj->ki", R, w * I), "K": 0.5 * np.sum(I * w**2, axis=1)}


def report(r, p):
    print(f"spin about the {p.axis} axis, {p.turns:g} turns a second, {p.tilt:g} deg off")
    if len(r["flips"]):
        more = ", and so on" if len(r["flips"]) > 6 else ""
        print(f"it turns over at t = {', '.join(f'{x:.2f}' for x in r['flips'][:6])} s{more}")
    else:
        off = np.degrees(np.arccos(np.clip(np.abs(r["w"][:, r["i"]]) / np.linalg.norm(r["w"], axis=1), -1, 1))).max()
        print(f"it doesn't turn over in these {p.t_end:g} s: at most {off:.1f} deg between the spin and the axis")
    print(f"energy changes by {np.ptp(r['K']) / r['K'][0]:.1e}, angular momentum by "
          f"{np.linalg.norm(r['L'] - r['L'][0], axis=1).max() / np.linalg.norm(r['L'][0]):.1e} (both should be 0)")


def plot(fig, r, p):
    ax = fig.add_subplot()
    for k, color in enumerate([pl.STATE, pl.MEASURED, pl.COMMAND]):
        ax.plot(r["t"], r["w"][:, k] / (2 * np.pi), color=color, label=f"about axis {k + 1}, I = {r['I'][k]:.4f} kg m$^2$")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("angular velocity in the box's axes [turns/s]")
    ax.legend(fontsize=8)


def verify(r, p):
    assert len(r["flips"]) >= 2
    assert np.ptp(r["K"]) / r["K"][0] < 1e-6
    assert np.linalg.norm(r["L"] - r["L"][0], axis=1).max() / np.linalg.norm(r["L"][0]) < 1e-6


EXPERIMENT = Experiment(
    "The middle axis: a box that turns itself over", run, report, plot, verify=verify, figsize=(8.0, 4.4),
    params=[
        Param("axis", "middle", choices=["smallest", "middle", "largest"], help="spin it about the axis with this moment of inertia"),
        Param("a", 0.24, 0.05, 0.6, "m", "the box's length"),
        Param("b", 0.16, 0.05, 0.6, "m", "its width"),
        Param("c", 0.04, 0.02, 0.6, "m", "its thickness"),
        Param("turns", 1.5, 0.2, 5.0, "1/s", "how fast it spins"),
        Param("tilt", 1.0, 0.0, 30.0, "deg", "how far the spin is off the axis"),
        Param("t_end", 8.0, 1.0, 20.0, "s", "how long it flies (in space it can)"),
        Param("dt", 0.002, 0.0005, 0.01, "s", "integration step"),
    ],
    tries=[
        ("--axis smallest", "about the long axis: steady"),
        ("--axis largest", "about the short axis, as a frisbee: steady"),
        ("--tilt 0.01", "a hundred times more careful: it flips all the same, only later"),
        ("--b 0.24", "two equal sides: there is no middle axis any more, and the box doesn't flip, it only drifts slowly"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
