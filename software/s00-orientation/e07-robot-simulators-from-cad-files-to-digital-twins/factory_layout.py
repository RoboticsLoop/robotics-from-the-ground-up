"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
Where should the robot stand? The question that engineers asked their first simulators of factory robots.

A robot with two joints takes a part at one place and puts it down at another one. Every joint starts, runs at its
highest speed and brakes; the slower one sets the time. Stand somewhere else, and the joints have to turn less, or
more. So we try every place on a grid, before anything is bolted to the floor.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

LINKS, SPEED, ACC, GRIP = (0.55, 0.45), np.array([2.2, 3.0]), np.array([7.0, 10.0]), 0.25   # m, rad/s, rad/s^2, s
PICK, PLACE = np.array([-0.45, 0.6]), np.array([0.55, 0.75])


def joints(p, elbow):
    """Both joint angles for a hand at p (measured from the base), or None if it's out of reach."""
    a, b = LINKS
    c = (p @ p - a * a - b * b) / (2 * a * b)
    if abs(c) > 0.98:
        return None
    q2 = elbow * np.arccos(c)
    return np.array([np.arctan2(p[1], p[0]) - np.arctan2(b * np.sin(q2), a + b * np.cos(q2)), q2])


def takes(turn):
    """The time that each joint needs for its turn: speed up, run, brake."""
    turn = abs(turn)
    return np.where(turn < SPEED**2 / ACC, 2 * np.sqrt(turn / ACC), turn / SPEED + SPEED / ACC)


def move(base):
    """The fastest way from the pick to the place: its time, and the joints at both ends."""
    best = None
    for e in (1, -1):
        q = [joints(p - base, e) for p in (PICK, PLACE)]
        if q[0] is None or q[1] is None:
            continue
        d = q[1] - q[0]
        d[0] = (d[0] + np.pi) % (2 * np.pi) - np.pi
        t = takes(d).max()
        if best is None or t < best[0]:
            best = t, q[0], q[0] + d
    return best


def way(t, T, d):
    """How far a joint has turned at the time t, if its turn d takes the time T (the faster joint has to slow down)."""
    k = max(range(2), key=lambda i: takes(d)[i])
    v, a, D = SPEED[k], ACC[k], abs(d[k])
    up = min(v / a, np.sqrt(D / a))
    t = np.clip(t, 0, T)
    steady = a * up**2 / 2 + a * up * (t - up)
    s = np.where(t < up, a * t**2 / 2, np.where(t > T - up, D - a * (T - t) ** 2 / 2, steady))
    return s / D


def run(first_x, first_y, n):
    if move(np.array([first_x, first_y])) is None:
        raise SystemExit("from there, the arm doesn't reach both places: choose another first_x or first_y")
    xs, ys = np.linspace(-0.9, 0.9, int(n)), np.linspace(-0.35, 1.6, int(n))
    T = np.full((len(ys), len(xs)), np.nan)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            b = np.array([x, y])
            if min(np.linalg.norm(b - PICK), np.linalg.norm(b - PLACE)) > 0.3 and (m := move(b)):
                T[i, j] = 2 * (m[0] + GRIP)
    i, j = np.unravel_index(np.nanargmin(T), T.shape)
    first, best = np.array([first_x, first_y]), np.array([xs[j], ys[i]])
    return {"xs": xs, "ys": ys, "T": T, "first": first, "best": best, "a": move(first), "b": move(best)}


def report(r, p):
    a, b = (2 * (m[0] + GRIP) for m in (r["a"], r["b"]))
    (x, y), (x_, y_) = (np.round(r[k], 2) + 0.0 for k in ("first", "best"))
    print(f"at ({x:.2f}, {y:.2f}) m one part takes {a:.2f} s, at ({x_:.2f}, {y_:.2f}) m {b:.2f} s")
    print(f"in an hour {3600 / a:.0f} parts and {3600 / b:.0f}")


def plot(fig, r, p):
    ax = fig.subplots()
    im = ax.pcolormesh(r["xs"], r["ys"], r["T"], cmap="viridis_r")
    fig.colorbar(im, label="time for one part [s]")
    for q, name in ((PICK, "pick"), (PLACE, "place"), (r["first"], "first idea"), (r["best"], "best place")):
        ax.plot(*q, "o", color="k")
        ax.annotate(name, q, xytext=(6, 4), textcoords="offset points")
    pl.equal(ax)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def verify(r, p):
    """Forward kinematics brings the hand to both places; a joint moved in small steps, at its limits, takes as long."""
    for base, m in ((r["first"], r["a"]), (r["best"], r["b"])):
        for q, goal in ((m[1], PICK), (m[2], PLACE)):
            hand = base + sum(L * np.array([np.cos(w), np.sin(w)]) for L, w in zip(LINKS, (q[0], q.sum())))
            assert np.linalg.norm(hand - goal) < 1e-9
        slow = 0.0
        for d, v_max, a in zip(abs(m[2] - m[1]), SPEED, ACC):
            x, v, t, dt = 0.0, 0.0, 0.0, 1e-5
            while x < d and t < 10:                                          # full power, until braking is just enough
                v = min(v + a * dt, v_max, np.sqrt(max(0.0, 2 * a * (d - x))) + 1e-9)
                x, t = x + v * dt, t + dt
                if d - x < 1e-6:
                    break
            slow = max(slow, t)
        assert abs(slow - m[0]) < 0.01, (slow, m[0])
        t = np.linspace(0, m[0], 2001)
        s = way(t, m[0], m[2] - m[1])
        w = np.gradient(s, t)[:, None] * (m[2] - m[1])
        assert abs(s[0]) < 1e-9 and abs(s[-1] - 1) < 1e-9 and (abs(w) <= SPEED * 1.001).all()


EXPERIMENT = Experiment(
    "Where should the robot stand?", run, report, plot, verify=verify, figsize=(6.0, 5.2),
    params=[
        Param("first_x", 0.05, -0.9, 0.9, "m", "the first idea for the robot's place"),
        Param("first_y", 0.4, -0.35, 1.6, "m", "its other coordinate"),
        Param("n", 61, 11, 151, "", "places along each side of the grid"),
    ],
    tries=[("--first_y 0.1", "further away from both: the shoulder, the joint that sets the time, turns less")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
