"""Robotics from the Ground Up - Episode 0.4, "The Mathematics of Robotics"
Causal inference on a delivery robot's logs: seeing isn't doing.

The structural causal model behind the logs (all of it simulated here, so the truth is known):

    Z := crowded or quiet               a coin with P(crowded) = p_crowd
    X := slow or fast                   the robot slows down in most crowds: P(slow | crowded), P(slow | quiet)
    D ~ exponential, mean m_Z           the distance at which somebody steps out in front of it [m]
    Y := 1 if D < v t_r + v^2 / (2 a)   a collision, if the robot can't stop in that distance

Z causes both X and Y, so P(Y | X), the plain comparison, mixes the effect of the speed with that of the crowd.
What would happen if we set the speed, P(Y | do(X)), comes from the same logs with the adjustment formula

    P(Y | do(x)) = sum over z of P(Y | x, z) P(z)

or from an experiment in which a coin chooses the speed. With the model itself, even a counterfactual can be
computed for one trip: keep its D, change its speed.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

SLOW, FAST = 0, 1
QUIET, CROWD = 0, 1


def stopping(v, t_r, a):
    """Distance to a standstill: reaction, then braking."""
    return v * t_r + v**2 / (2 * a)


def trips(N, p_crowd, slow_crowd, slow_quiet, d_crowd, d_quiet, v_slow, v_fast, t_r, a, rng, coin=False):
    """N trips: crowd z, speed x, distance d and collision y. coin=True: a coin chooses the speed."""
    z = (rng.random(N) < p_crowd).astype(int)
    p_slow = np.full(N, 0.5) if coin else np.where(z == CROWD, slow_crowd, slow_quiet)
    x = (rng.random(N) >= p_slow).astype(int)
    d = rng.exponential(np.where(z == CROWD, d_crowd, d_quiet))
    y = (d < stopping(np.where(x == SLOW, v_slow, v_fast), t_r, a)).astype(int)
    return z, x, d, y


def share(y):
    """The share of collisions among some trips; nan if there is no such trip."""
    return y.mean() if len(y) else np.nan


def seen(z, x, y):
    """P(y=1 | x) for x = slow, fast."""
    return np.array([share(y[x == k]) for k in (SLOW, FAST)])


def by_crowd(z, x, y):
    """P(y=1 | x, z): rows quiet, crowded; columns slow, fast."""
    return np.array([[share(y[(z == c) & (x == k)]) for k in (SLOW, FAST)] for c in (QUIET, CROWD)])


def adjusted(z, x, y):
    """P(y=1 | do(x)) by the adjustment formula, over the crowds that occur. It needs trips at both speeds in each of
    them; nan if there are none."""
    pz = np.array([np.mean(z == QUIET), np.mean(z == CROWD)])
    return np.where(pz[:, None] > 0, pz[:, None] * by_crowd(z, x, y), 0.0).sum(axis=0)


def exact(p_crowd, slow_crowd, slow_quiet, d_crowd, d_quiet, v_slow, v_fast, t_r, a):
    """The model's own probabilities: P(y | x, z), P(y | x), P(y | do(x))."""
    s = np.array([stopping(v_slow, t_r, a), stopping(v_fast, t_r, a)])
    pyxz = 1 - np.exp(-s[None, :] / np.array([d_quiet, d_crowd])[:, None])
    pz = np.array([1 - p_crowd, p_crowd])
    px = np.array([[slow_quiet, 1 - slow_quiet], [slow_crowd, 1 - slow_crowd]])       # rows quiet, crowded
    w = pz[:, None] * px / (pz @ px)                                                  # P(z | x)
    return pyxz, (w * pyxz).sum(axis=0), pz @ pyxz


def run(N, p_crowd, slow_crowd, slow_quiet, d_crowd, d_quiet, v_slow, v_fast, t_r, a, seed):
    rng = np.random.default_rng(seed)
    world = (p_crowd, slow_crowd, slow_quiet, d_crowd, d_quiet, v_slow, v_fast, t_r, a)
    z, x, d, y = trips(N, *world, rng)
    z2, x2, d2, y2 = trips(N, *world, rng, coin=True)
    return {"z": z, "x": x, "d": d, "y": y, "seen": seen(z, x, y), "by_crowd": by_crowd(z, x, y), "adjusted": adjusted(z, x, y),
            "coin": seen(z2, x2, y2), "z2": z2, "x2": x2, "y2": y2, "exact": exact(*world), "stop": (stopping(v_slow, t_r, a), stopping(v_fast, t_r, a))}


def report(r, p):
    one = lambda x: f"{'-':>7}" if np.isnan(x) else f"{100 * x:5.1f} %"
    pc = lambda v: f"slow {one(v[SLOW])}   fast {one(v[FAST])}"
    print(f"collisions in {p.N} trips")
    print(f"  as logged                P(y | x)      {pc(r['seen'])}")
    print(f"  only the quiet trips     P(y | x, z)   {pc(r['by_crowd'][QUIET])}")
    print(f"  only the crowded trips   P(y | x, z)   {pc(r['by_crowd'][CROWD])}")
    print(f"  adjusted for the crowd   P(y | do(x))  {pc(r['adjusted'])}")
    print(f"  a coin sets the speed    P(y | x)      {pc(r['coin'])}")
    print(f"  the model's own truth    P(y | do(x))  {pc(r['exact'][2])}\n")
    if np.isnan(r["by_crowd"]).any():
        print("-: these logs hold no such trip" + (", and the adjustment needs trips at both speeds in every crowd"
                                                   if np.isnan(r["adjusted"]).any() else "") + "\n")
    print(f"one trip again: somebody steps out 0.80 m ahead. Fast, the robot needs {r['stop'][1]:.2f} m to stop: "
          f"{'a collision' if r['stop'][1] > 0.8 else 'no collision'}.")
    slow = r["stop"][0]
    outcome = "a collision as well" if slow > 0.8 else f"no collision, with {0.8 - slow:.2f} m to spare"
    print(f"Slow, it would have needed {slow:.2f} m: {outcome}.")


def plot(fig, r, p):
    ax = fig.subplots(1, 4, sharey=True)
    rows = [("as logged", r["seen"]), ("quiet", r["by_crowd"][QUIET]), ("crowded", r["by_crowd"][CROWD]), ("adjusted", r["adjusted"])]
    for a, (name, v) in zip(ax, rows):
        a.bar(["slow", "fast"], 100 * v, color=[pl.STATE, pl.COMMAND])
        a.set_title(name)
    ax[3].plot([0, 1], 100 * r["coin"], "D", color=pl.TARGET, label="a coin sets the speed")
    ax[3].legend(fontsize=8)
    ax[0].set_ylabel("collisions [%]")


def verify(r, p):
    """Seen and done disagree, the adjustment and the coin agree with the truth (within four standard deviations)."""
    assert r["seen"][SLOW] > r["seen"][FAST] and r["adjusted"][SLOW] < r["adjusted"][FAST]
    assert (r["by_crowd"][:, SLOW] < r["by_crowd"][:, FAST]).all()
    truth = r["exact"][2]
    sd = np.sqrt(truth * (1 - truth) / (p.N / 2))
    assert (np.abs(r["coin"] - truth) < 4 * sd).all()
    n = np.array([[np.sum((r["z"] == c) & (r["x"] == k)) for k in (SLOW, FAST)] for c in (QUIET, CROWD)])
    pyxz, pz = r["exact"][0], np.array([1 - p.p_crowd, p.p_crowd])[:, None]
    assert (np.abs(r["adjusted"] - truth) < 4 * np.sqrt((pz**2 * pyxz * (1 - pyxz) / n).sum(axis=0))).all()


EXPERIMENT = Experiment(
    "A delivery robot's logs: seeing isn't doing", run, report, plot, verify=verify, figsize=(11.0, 4.0),
    params=[
        Param("N", 10000, 200, 1000000, "", "trips"),
        Param("p_crowd", 0.5, 0.0, 1.0, "", "share of crowded trips"),
        Param("slow_crowd", 0.9, 0.01, 0.99, "", "how often the robot goes slowly in a crowd"),
        Param("slow_quiet", 0.1, 0.01, 0.99, "", "how often it goes slowly when it's quiet"),
        Param("d_crowd", 4.0, 0.5, 100.0, "m", "mean distance at which somebody steps out, in a crowd"),
        Param("d_quiet", 36.0, 0.5, 100.0, "m", "the same when it's quiet"),
        Param("v_slow", 0.6, 0.1, 3.0, "m/s", "slow"),
        Param("v_fast", 1.2, 0.1, 3.0, "m/s", "fast"),
        Param("t_r", 0.3, 0.0, 2.0, "s", "reaction time"),
        Param("a", 1.0, 0.2, 5.0, "m/s^2", "braking"),
        Param("seed", 1, 1, 100, "", "random seed"),
    ],
    tries=[
        ("--slow_crowd 0.5 --slow_quiet 0.5", "the crowd has no say in the speed"),
        ("--d_crowd 36", "the crowd doesn't cause collisions"),
        ("--N 400", "a small log"),
        ("--N 1000000", "a huge log"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
