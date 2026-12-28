"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
A rule that keeps any policy safe, because it comes from physics and not from data.

A rover drives towards a wall. A network asks for a speed, and here it asks for anything: random speeds, the worst network
there is. A robot that brakes with the deceleration a needs the distance v^2 / (2 a) to stop. So a filter between the network
and the wheels lets through no speed from which the rover could not stop in the free distance d:

    v^2 / (2 a) <= d,      v <= sqrt(2 a d)

The filter is asked every T seconds, and during that time the rover still moves. Counting it, v T + v^2 / (2 a) <= d, which is

    v <= -a T + sqrt((a T)^2 + 2 a d)

If the rover is faster than that, it brakes as hard as it can until the next decision. Full braking takes as much from
v^2 / (2 a) as from d, so a rover that could stop before can still stop after.

The promise holds for every network, but only if a and d are true: a worn brake or a blind lidar breaks it. Checking them is
the engineer's job (Seasons 10 and 16).
"""

import math

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

SECONDS = 8.0                               # how long the rover drives, to the nearest whole decision


def allowed(d, a, T):
    """The fastest speed [m/s] from which the rover can still stop within d [m], one period from now."""
    return max(0.0, -a * T + math.sqrt((a * T) ** 2 + 2.0 * a * max(d, 0.0)))


def requests(t, v_max, seed):
    """What the network asks for: a speed that wanders anywhere between 0 and v_max."""
    rng = np.random.default_rng(seed)
    waves = sum(rng.uniform(0.4, 1.0) * np.sin(rng.uniform(1.0, 5.0) * t + rng.uniform(0, 6.3)) for _ in range(4))
    return v_max * np.clip(0.75 + 0.35 * waves, 0.0, 1.0)


def ride(d0, a, v_max, T, filtered, seed, brake=1.0, t_end=SECONDS):
    """The rover's drive: time, free distance, speed and request. brake: the share of the braking a that it really has."""
    n, fine = int(round(t_end / T)), 20
    ask = requests(np.arange(n) * T, v_max, seed).tolist()
    down, up = -brake * a * T / fine, a * T / fine                         # what the wheels can change in one fine step
    d, v, out = d0, 0.0, []
    for k in range(n):
        goal = ask[k]
        if filtered:
            goal = min(goal, allowed(d, a, T)) if v <= allowed(d, a, T) else 0.0
        out.append((k * T, d, v, ask[k]))
        for _ in range(fine):                                             # the wheels follow the command as fast as they can
            dv = min(max(goal - v, down), up)
            d -= (v + dv / 2) * T / fine
            v += dv
            if d <= 0 and v > 1e-9:
                out.append(((k + 1) * T, 0.0, v, ask[k]))
                return np.array(out).T, v
    out.append((n * T, d, v, ask[-1]))
    return np.array(out).T, 0.0


def run(d0, a, v_max, T, brake, seed):
    ways = {"without the filter": False, "with the filter": True}
    out = {name: ride(d0, a, v_max, T, on, seed, brake) for name, on in ways.items()}
    crashes = {name: sum(int(ride(d0, a, v_max, T, on, s, brake)[1] > 0) for s in range(100)) for name, on in ways.items()}
    return {"rides": out, "crashes": crashes}


def report(r, p):
    worn = f" (with its worn brake really {p.v_max ** 2 / (2 * p.brake * p.a):.2f} m)" if p.brake < 1 else ""
    print(f"the rule   from {p.v_max:g} m/s the rover needs {p.v_max ** 2 / (2 * p.a):.2f} m to stop{worn}; "
          f"{p.d0:g} m before the wall it may drive {allowed(p.d0, p.a, p.T):.2f} m/s")
    print(f"the drive  {round(SECONDS / p.T) * p.T:.3g} s, with network {p.seed}, and then with each of the networks 0 to 99")
    for name, (path, hit) in r["rides"].items():
        end = f"it hits the wall at {hit:.2f} m/s" if hit else f"it ends {abs(path[1][-1]):.2f} m before the wall"
        print(f"{name:20s} {end};  {r['crashes'][name]:3d} of the 100 hit it")


def plot(fig, r, p):
    ax = fig.add_subplot()
    d = np.linspace(0, p.d0, 300)
    ax.plot(d, np.sqrt(2 * p.brake * p.a * d), color=pl.TARGET, ls="--", lw=1, label="faster than this it can't stop")
    ax.plot(d, [allowed(x, p.a, p.T) for x in d], color=pl.TARGET, lw=2, label="the filter's limit, one period ahead")
    for (name, (path, hit)), color in zip(r["rides"].items(), (pl.MODEL, pl.STATE)):
        ax.plot(path[1], path[2], color=color, label=name)
    path = r["rides"]["with the filter"][0]
    ax.plot(path[1], path[3], ".", ms=3, color=pl.COMMAND, label="what the network asks for")
    ax.set_xlim(p.d0, 0)
    ax.set_xlabel("free distance to the wall [m]")
    ax.set_ylabel("speed [m/s]")
    ax.legend(fontsize=8, loc="upper right")


def verify(r, p):
    """The numbers of the video: 1 m to stop from 2 m/s, and no network gets the rover into the wall."""
    assert p.v_max ** 2 / (2 * p.a) == 1.0 and r["crashes"]["with the filter"] == 0, r["crashes"]
    assert r["crashes"]["without the filter"] == 100, r["crashes"]
    path = r["rides"]["with the filter"][0]
    assert all(v * v / (2 * p.a) <= d + 1e-9 for d, v in zip(path[1], path[2]))


EXPERIMENT = Experiment(
    "Never faster than you can stop", run, report, plot, verify=verify, figsize=(9.0, 5.0),
    params=[
        Param("d0", 4.0, 0.5, 10.0, "m", "free distance at the start"),
        Param("a", 2.0, 0.3, 6.0, "m/s^2", "how hard the rover can brake"),
        Param("v_max", 2.0, 0.2, 4.0, "m/s", "the fastest speed the network can ask for"),
        Param("T", 0.02, 0.01, 0.5, "s", "time between two decisions"),
        Param("brake", 1.0, 0.2, 1.0, "", "the share of a that the worn brake really gives"),
        Param("seed", 0, 0, 99, "", "which network"),
    ],
    tries=[
        ("--brake 0.6", "a worn brake: the rule is only as good as the number in it"),
        ("--T 0.5", "only two decisions a second: the rule has to be more careful"),
        ("--a 6", "better brakes: the network may drive faster for longer"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
