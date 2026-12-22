"""Robotics from the Ground Up - Episode 0.4, "The Mathematics of Robotics"
A joint's encoder, differentiated: why a smaller step isn't always a better one.

A joint turns from rest to rest (the move with the least jerk) and an encoder reads it in whole counts of
c = 2 pi / cpr, which scatter around the angle by about c / sqrt(12). With readings h apart,

    q_dot  ~ (q(t + h) - q(t - h)) / (2 h)             error  h^2 / 6 |q'''|    and noise  sigma / (sqrt(2) h)
    q_ddot ~ (q(t + h) - 2 q(t) + q(t - h)) / h^2      error  h^2 / 12 |q''''|  and noise  sqrt(6) sigma / h^2

The first error shrinks with the step, the second one grows: there is a best step, and it isn't zero.

The joint is fastest halfway, at 15/8 turn / T, and its acceleration is at most 10/sqrt(3) turn / T^2.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def move(t, turn, T):
    """Angle, speed and acceleration of the joint [rad, s]."""
    s = np.clip(np.asarray(t, float) / T, 0.0, 1.0)
    return (turn * (10 * s**3 - 15 * s**4 + 6 * s**5), turn * (30 * s**2 - 60 * s**3 + 30 * s**4) / T,
            turn * (60 * s - 180 * s**2 + 120 * s**3) / T**2)


def encoder(q, cpr):
    """What the encoder says: the nearest whole count."""
    c = 2 * np.pi / cpr
    return c * np.round(np.asarray(q) / c)


def differences(q, h):
    """Central differences of readings h apart: speed and acceleration at the inner samples."""
    return (q[2:] - q[:-2]) / (2 * h), (q[2:] - 2 * q[1:-1] + q[:-2]) / h**2


def errors(h, turn, T, cpr, exact=False):
    """RMS errors of the angle, the speed and the acceleration for readings h apart."""
    t = np.arange(0.0, T + h / 2, h)
    q, v, a = move(t, turn, T)
    y = q if exact else encoder(q, cpr)
    v_h, a_h = differences(y, h)
    rms = lambda e: float(np.sqrt(np.mean(e**2)))
    return rms(y - q), rms(v_h - v[1:-1]), rms(a_h - a[1:-1])


def run(turn, T, cpr, h):
    d = np.radians(turn)
    t = np.arange(0.0, T + h / 2, h)
    if len(t) < 3:
        raise SystemExit(f"only {len(t)} readings of a move of {T:g} s: an acceleration needs three, so take a smaller step h")
    q, v, a = move(t, d, T)
    y = encoder(q, cpr)
    v_h, a_h = differences(y, h)
    steps = np.geomspace(T / 2000, T / 8, 60)
    sweep = np.degrees([errors(s, d, T, cpr) for s in steps])
    exact = np.degrees([errors(s, d, T, cpr, exact=True) for s in steps])
    return {"t": t, "q": q, "v": v, "a": a, "y": y, "v_h": v_h, "a_h": a_h, "rms": np.degrees(errors(h, d, T, cpr)),
            "peak_v": 15 / 8 * turn / T, "peak_a": 10 / np.sqrt(3) * turn / T**2, "steps": steps, "sweep": sweep, "exact": exact,
            "best_v": sweep[:, 1].argmin(), "best_a": sweep[:, 2].argmin()}


def best_step(r, k):
    """The step number k of the sweep in words: at an end of the sweep, the best one may lie beyond it."""
    word = "less than" if k == 0 else "more than" if k == len(r["steps"]) - 1 else "about"
    ms = 1000 * r["steps"][k]
    return f"{word} {ms:.0f} ms" if ms >= 2 else f"{word} {ms:.2g} ms"


def report(r, p):
    print(f"a joint turns {p.turn:g} deg in {p.T:g} s: at most {r['peak_v']:.0f} deg/s and {r['peak_a']:.0f} deg/s^2")
    print(f"its encoder has {p.cpr} counts per turn (one is {360 / p.cpr:.3f} deg) and is read every {1000 * p.h:g} ms\n")
    print(f"RMS error of the angle         {r['rms'][0]:8.3f} deg")
    print(f"RMS error of the speed         {r['rms'][1]:8.2f} deg/s")
    print(f"RMS error of the acceleration  {r['rms'][2]:8.0f} deg/s^2\n")
    print(f"best step for the speed: {best_step(r, r['best_v'])} ({r['sweep'][:, 1].min():.2f} deg/s off); "
          f"for the acceleration: {best_step(r, r['best_a'])} ({r['sweep'][:, 2].min():.0f} deg/s^2 off)")


def plot(fig, r, p):
    ax = fig.subplots(2, 2)
    d = np.degrees
    ax[0, 0].plot(r["t"], d(r["y"]), color=pl.MEASURED, label="encoder")
    ax[0, 0].plot(r["t"], d(r["q"]), "--", color=pl.STATE, label="true")
    ax[0, 0].set_ylabel("angle [deg]")
    ax[0, 1].plot(r["t"][1:-1], d(r["v_h"]), color=pl.MEASURED, lw=0.8)
    ax[0, 1].plot(r["t"], d(r["v"]), "--", color=pl.STATE)
    ax[0, 1].set_ylabel("speed [deg/s]")
    ax[1, 0].plot(r["t"][1:-1], d(r["a_h"]), color=pl.MEASURED, lw=0.6)
    ax[1, 0].plot(r["t"], d(r["a"]), "--", color=pl.STATE)
    ax[1, 0].set_ylabel("acceleration [deg/s^2]")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlabel("time [s]")
    ax[0, 0].legend(fontsize=8)
    ax[1, 1].loglog(1000 * r["steps"], r["sweep"][:, 1], color=pl.MEASURED, label="speed, with the encoder [deg/s]")
    ax[1, 1].loglog(1000 * r["steps"], r["exact"][:, 1], ":", color=pl.MEASURED, label="speed, exact readings")
    ax[1, 1].loglog(1000 * r["steps"], r["sweep"][:, 2], color=pl.TARGET, label="acceleration [deg/s^2]")
    ax[1, 1].loglog(1000 * r["steps"], r["exact"][:, 2], ":", color=pl.TARGET, label="acceleration, exact readings")
    ax[1, 1].axvline(1000 * p.h, color=pl.COMMAND, lw=1)
    ax[1, 1].set_xlabel("step h [ms]")
    ax[1, 1].set_ylabel("RMS error")
    ax[1, 1].legend(fontsize=7)


def verify(r, p):
    """The numbers of the video, and the orders of both errors."""
    assert abs(r["peak_v"] - 84.4) < 0.1 and abs(r["peak_a"] - 130) < 0.5
    assert abs(r["rms"][0] - 0.025) < 0.002 and 1.4 < r["rms"][1] < 2.2 and 500 < r["rms"][2] < 720
    e1, e2 = errors(0.02, 1.0, 2.0, 1, exact=True), errors(0.01, 1.0, 2.0, 1, exact=True)
    assert abs(e1[1] / e2[1] - 4) < 0.05                                          # half the step, a quarter of the error


EXPERIMENT = Experiment(
    "Differentiate an encoder: the step can be too small", run, report, plot, verify=verify, figsize=(11.0, 7.0),
    params=[
        Param("turn", 90.0, 1.0, 360.0, "deg", "how far the joint turns"),
        Param("T", 2.0, 0.2, 10.0, "s", "duration of the move"),
        Param("cpr", 4096, 64, 1048576, "", "encoder counts per turn"),
        Param("h", 0.01, 0.001, 0.2, "s", "time between two readings"),
    ],
    tries=[
        ("--h 0.001", "read it ten times as often"),
        ("--h 0.1", "ten times less often"),
        ("--cpr 131072", "an encoder of 17 bits"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
