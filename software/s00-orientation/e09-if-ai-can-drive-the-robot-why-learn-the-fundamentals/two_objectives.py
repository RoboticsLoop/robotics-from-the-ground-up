"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
One pendulum, one motor, two objectives, and two different motions.

Both bring pendulum A from hanging still to standing still:

    the fastest     the shortest time. The motor always gives all it has, one way or the other, and only the moments at
                    which it changes sides are left to choose
    the coolest     the least heat in the motor, within a time limit. The heat in its copper grows with the square of
                    the current, so with the square of the torque: the integral of tau^2 dt

Which one is better? No data can say. Somebody has to choose the objective.

The coolest motion is found by gradient descent (L-BFGS) on the torque of every time step. The gradient comes from running
the equation of motion backwards in time, the same idea that trains a neural network (Episode 14.1). Six quick searches start
from six different first guesses, and the best of them goes on until there is nothing more to gain.
"""

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from one_line_of_physics import A
from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

INERTIA, WEIGHT, FRICTION = A.m * A.L ** 2, A.weight, A.b
H = 0.01                                    # s, one step of the coolest motion


def bang_bang(durations, tau_max, dt=None, n=60):
    """Full torque, changing sides after each duration: the end (theta, omega), or with dt the whole motion."""
    theta, omega, side, out = 0.0, 0.0, 1.0, [(0.0, 0.0, 0.0, tau_max)]
    f = lambda th, w: (side * tau_max - FRICTION * w - WEIGHT * math.sin(th)) / INERTIA
    for T in durations:
        steps = n if dt is None else max(1, round(T / dt))
        h = T / steps
        for _ in range(steps):
            a1 = f(theta, omega)
            a2 = f(theta + h / 2 * omega, omega + h / 2 * a1)
            a3 = f(theta + h / 2 * (omega + h / 2 * a1), omega + h / 2 * a2)
            a4 = f(theta + h * (omega + h / 2 * a2), omega + h * a3)
            theta, omega = theta + h * omega + h * h / 6 * (a1 + a2 + a3), omega + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            out.append((out[-1][0] + h, theta, omega, side * tau_max))
        side = -side
    return np.array(out).T if dt else np.array([theta, omega])


@lru_cache(maxsize=32)
def fastest(tau_max):
    """The switching times with the smallest sum that end at the top, at rest."""
    best = None
    for guess in ((0.3, 0.7, 0.9, 0.3), (0.3, 0.6, 0.6, 0.2), (0.25, 0.6, 0.8, 0.9, 0.3), (0.2, 0.5, 0.7, 0.8, 0.9, 0.3),
                  (0.3, 0.8, 0.4)):
        for goal in (math.pi, -math.pi):
            r = minimize(lambda d: d.sum(), guess, method="SLSQP", bounds=[(0.0, 2.0)] * len(guess), options={"maxiter": 100},
                         constraints={"type": "eq", "fun": lambda d: bang_bang(d, tau_max) - (goal, 0.0)})
            if np.abs(bang_bang(r.x, tau_max) - (goal, 0.0)).max() < 1e-5 and (best is None or r.fun < best.sum() - 1e-6):
                best = r.x
    if best is None:
        return None
    sides = []                                                            # a side of no length is none, and its neighbors are one
    for k, T in enumerate(best):
        if T > 1e-6 and sides and sides[-1][0] == k % 2:
            sides[-1][1] += T
        elif T > 1e-6:
            sides.append([k % 2, T])
    return np.array([T for _, T in sides])                                # without its first side it swings the other way: just as good


@lru_cache(maxsize=32)
def coolest(limit, tau_max, seeds=6):
    """The torque of every time step that brings the ball up within the limit with the least heat."""
    n = round(limit / H)

    def roll(tau):
        theta, omega, th, w = [0.0], [0.0], 0.0, 0.0
        for push in tau.tolist():                                         # Python's own numbers are faster one at a time
            w += H * (push - FRICTION * w - WEIGHT * math.sin(th)) / INERTIA
            th += H * w
            theta.append(th)
            omega.append(w)
        return np.array(theta), np.array(omega)

    def cost(tau, goal, weight, pull):
        theta, omega = roll(tau)
        miss = np.array([theta[-1] - goal, omega[-1]])
        p, q = (pull + weight * miss).tolist()                            # how the end counts, carried back in time
        slope = []
        for push, cos in zip(tau[::-1].tolist(), np.cos(theta[-2::-1]).tolist()):
            q += H * p
            slope.append(2 * H * push + q * H / INERTIA)
            p -= q * H * WEIGHT * cos / INERTIA
            q *= 1 - H * FRICTION / INERTIA
        return H * np.sum(tau ** 2) + pull @ miss + weight / 2 * (miss @ miss), np.array(slope[::-1])

    def descend(tau, goal, **patience):
        """Downhill to less heat. The pull and the weight grow until the ball ends at the top, at rest."""
        pull, weight = np.zeros(2), 20.0
        for _ in range(6):
            tau = minimize(cost, tau, (goal, weight, pull), jac=True, method="L-BFGS-B", bounds=[(-tau_max, tau_max)] * n,
                           options=patience).x
            theta, omega = roll(tau)
            miss = np.array([theta[-1] - goal, omega[-1]])
            pull, weight = pull + weight * miss, 2 * weight
        return H * np.sum(tau ** 2) if np.abs(miss).max() < 5e-3 else math.inf, tau, theta, omega, goal

    t, found = np.arange(n) * H, []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        guess = rng.uniform(0.3, 1.2) * np.sin(rng.uniform(0.7, 0.95) * A.rate * t + rng.uniform(0, 6.3)) * np.clip(2 * t / limit, 0, 1)
        found.append(descend(guess, math.pi * (-1) ** seed, maxiter=200))
    heat, tau, _, _, goal = min(found, key=lambda way: way[0])
    if heat == math.inf:
        return None
    heat, tau, theta, omega, _ = descend(tau, goal, maxiter=2000, maxfun=6000, maxcor=30, ftol=1e-13)
    return heat, np.arange(n + 1) * H, theta, omega, np.append(tau, tau[-1])


def run(limit, tau_max):
    switches = fastest(tau_max)
    if switches is None:
        raise SystemExit("no fast motion found with this motor: try a stronger one")
    t, theta, omega, tau = bang_bang(switches, tau_max, dt=0.005)
    fast = tau_max ** 2 * switches.sum(), t, theta, omega, tau
    cool = coolest(limit, tau_max)
    if cool is None:
        raise SystemExit("no motion found within this limit: allow more time or a stronger motor")
    return {"the fastest": fast, "the coolest": cool}


def report(r, p):
    for name, (heat, t, _, _, tau) in r.items():
        print(f"{name}   {t[-1]:5.2f} s   heat {heat:5.2f} (N m)^2 s   largest torque {np.abs(tau).max():.2f} N m")
    fast, cool = r["the fastest"], r["the coolest"]
    print(f"the coolest takes {cool[1][-1] / fast[1][-1]:.1f} times as long, with {100 * cool[0] / fast[0]:.1f}% of the heat")


def plot(fig, r, p):
    top, bottom = fig.subplots(2, 1, sharex=True)
    for (name, (heat, t, theta, _, tau)), color in zip(r.items(), (pl.COMMAND, pl.MEASURED)):
        sign = np.sign(theta[-1])
        top.plot(t, sign * np.degrees(theta), color=color, label=f"{name}: {t[-1]:.1f} s, heat {heat:.1f}")
        bottom.plot(t, sign * tau, color=color)
    top.axhline(180, color=pl.TARGET, ls="--", lw=1)
    top.set_ylabel("angle [deg]")
    top.legend(fontsize=8)
    bottom.set_ylabel("torque [N m]")
    bottom.set_xlabel("time [s]")


def verify(r, p):
    """The numbers of the video: 2.2 s, and within ten seconds less than a fifth of the heat."""
    fast, cool = r["the fastest"], r["the coolest"]
    assert abs(fast[1][-1] - 2.243) < 2e-3 and abs(fast[0] - 8.97) < 0.02, (fast[1][-1], fast[0])
    assert abs(cool[0] - 1.567) < 2e-3 and cool[0] / fast[0] < 0.18, cool[0]


EXPERIMENT = Experiment(
    "Two objectives", run, report, plot, verify=verify, figsize=(9.0, 5.4),
    params=[
        Param("limit", 10.0, 3.0, 15.0, "s", "time limit of the coolest motion"),
        Param("tau_max", 2.0, 1.2, 4.0, "N m", "the motor's largest torque"),
    ],
    tries=[
        ("--limit 5", "half the time: 1.8 times the heat"),
        ("--limit 15", "more time: still cooler, but every second helps less"),
        ("--tau_max 4", "a motor twice as strong: up in 1.2 s, with more than twice the heat"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
