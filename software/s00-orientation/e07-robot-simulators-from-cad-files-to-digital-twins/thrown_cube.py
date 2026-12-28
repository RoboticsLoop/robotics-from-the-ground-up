"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
Why contact is the weak point: the same throw of a cube, with the friction a few percent off.

In the air both cubes move alike, because gravity is known well. At the first touch the friction decides how much spin
each of them keeps, so they leave the floor a little differently. Most pairs still end close together, but in some
throws one cube tips over an edge that the other doesn't, and they end a whole cube apart. Here MuJoCo throws a cube
of 10 cm many times, once with friction mu and once with mu (1 + error), and measures how far apart the two cubes end.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def scene(mu, dt=0.001):
    return f"""<mujoco><option timestep="{dt}" cone="elliptic" impratio="10" integrator="implicitfast"/><worldbody>
      <geom type="plane" size="5 5 0.1" friction="{mu} 0.002 0.0001"/>
      <body name="cube" pos="0 0 0.35"><freejoint/>
        <geom type="box" size="0.05 0.05 0.05" mass="0.37" friction="{mu} 0.002 0.0001"/></body>
      </worldbody></mujoco>"""


def throw(mu, v, w, t_end=2.0, log=False):
    """Where the cube comes to rest [m], or its whole path: position and quaternion at every step."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(scene(mu))
    d = mujoco.MjData(m)
    d.qvel[:3], d.qvel[3:] = v, w
    n = int(round(t_end / m.opt.timestep))
    if not log:
        mujoco.mj_step(m, d, n)
        return d.qpos[:3].copy()
    out = np.empty((n + 1, 7))
    for k in range(n + 1):
        out[k] = d.qpos
        mujoco.mj_step(m, d)
    return out


def throws(n, seed):
    """n throws by hand: forward at 0.5 to 1.5 m/s, a little sideways, spinning at up to 8 rad/s about every axis."""
    rng = np.random.default_rng(seed)
    return [((rng.uniform(0.5, 1.5), rng.uniform(-0.3, 0.3), 0.0), rng.uniform(-8, 8, 3)) for _ in range(n)]


def run(mu, error, n, seed):
    a = np.array([throw(mu, *t) for t in throws(n, seed)])
    b = np.array([throw(mu * (1 + error / 100), *t) for t in throws(n, seed)])
    apart, travel = (1000 * np.linalg.norm(q[:, :2], axis=1) for q in (a - b, a))
    return {"a": a, "b": b, "apart": apart, "travel": travel}


def report(r, p):
    q = r["apart"]
    print(f"{p.n} throw{'s' * (p.n != 1)} of a cube of 100 mm, "
          f"with friction {p.mu:g} and {p.mu * (1 + p.error / 100):.3g}")
    spread = f" (median; from {q.min():.0f} to {q.max():.0f})" if p.n > 1 else ""
    print(f"the two cubes end {np.median(q):.0f} mm apart{spread}, after {np.median(r['travel']):.0f} mm")


def plot(fig, r, p):
    ax = fig.add_subplot()
    for a, b in zip(r["a"], r["b"]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=pl.MODEL, lw=1)
    ax.plot(r["a"][:, 0], r["a"][:, 1], "o", color=pl.STATE, label=f"friction {p.mu:g}")
    ax.plot(r["b"][:, 0], r["b"][:, 1], "o", color=pl.TARGET, label=f"friction {p.mu * (1 + p.error / 100):.3g}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    pl.equal(ax)
    ax.legend()


def verify(r, p):
    assert 5 < np.median(r["apart"]) < 60 and r["apart"].max() > 100
    assert np.all(np.abs(r["a"][:, 2] - 0.05) < 0.002)                     # every cube lies flat on one of its faces
    same = throw(p.mu, *throws(1, p.seed)[0]) - r["a"][0]
    assert np.abs(same).max() == 0                                         # the same throw twice: exactly the same end


EXPERIMENT = Experiment(
    "The same throw, twice", run, report, plot, verify=verify, figsize=(8.0, 4.8), needs=("mujoco",),
    params=[
        Param("mu", 0.5, 0.05, 1.2, "", "friction of the first cube"),
        Param("error", 10.0, 0.0, 50.0, "%", "how wrong the friction of the second one is"),
        Param("n", 40, 1, 200, "", "number of throws"),
        Param("seed", 0, 0, 20, "", "another set of throws"),
    ],
    tries=[
        ("--error 0", "the same number twice: every pair ends in the same place, to the last digit"),
        ("--error 1", "one percent off: every pair ends less than 1 cm apart"),
        ("--error 50", "half as much again: typically 2 cm apart, and the worst pair more than a whole cube"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
