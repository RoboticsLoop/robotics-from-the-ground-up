"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
A digital twin in twenty lines: it follows a joint that gets stiffer, and says when its motor will be too hot.

The "real" joint here is simulated too. Its friction grows from week to week, and nobody knows the law. Once a week
the robot sends the motor current of the same test move. The twin has the same equations with one number to correct,
the friction F:

    current      i = (T_load + F) / K                      (K: torque per ampere, gearbox included)
    temperature  T = T_room + R_th R i^2                   (after an hour of work)

Every week it finds the F that explains the measurement, puts a line through the last few weeks, and runs ahead to the
week in which the winding reaches its limit. The robot can then slow down, or get its grease, in time.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

K, T_LOAD, ROOM, HEAT = 10.0, 30.0, 25.0, 3.4   # N m/A, N m, deg C, K/A^2


def friction(week):
    """The truth, which the twin doesn't know [N m]."""
    return 4.0 + 0.62 * week + 0.006 * week**2


def temperature(F):
    return ROOM + HEAT * ((T_LOAD + F) / K) ** 2


def run(week, last, limit, noise, seed):
    rng = np.random.default_rng(seed)
    w = np.arange(int(week) + 1)
    i = (T_LOAD + friction(w)) / K + rng.normal(0, noise, len(w))   # what the robot sends
    F = K * i - T_LOAD                                              # the twin's friction explains it
    slope, start = np.polyfit(w[-last:], F[-last:], 1)
    F_max = K * np.sqrt((limit - ROOM) / HEAT) - T_LOAD  # the friction at which the winding reaches the limit
    ahead = (F_max - start) / slope if slope > 0 else np.inf
    fine = np.linspace(0, 60, 60001)
    truth = fine[np.argmax(friction(fine) >= F_max)]
    return {"w": w, "i": i, "F": F, "slope": slope, "start": start, "F_max": F_max, "ahead": ahead, "truth": truth}


def report(r, p):
    now = r["w"][-1]
    print(f"week {now}: {r['i'][-1]:.2f} A, so the friction is {r['F'][-1]:.1f} N m, "
          f"and it grows by {round(r['slope'], 2) + 0:.2f} N m a week")
    print(f"the winding is at {temperature(r['F'][-1]):.0f} deg C today; "
          f"the limit of {p.limit:.0f} deg C comes at {r['F_max']:.1f} N m")
    really = f"; it would really come in week {r['truth']:.1f}"
    if r["slope"] <= 0:
        print("the twin sees no growth in these weeks, so it can't name a week" + really)
    elif r["ahead"] < now:
        print(f"by the twin's line the limit is reached by now (week {r['ahead']:.1f})" + really)
    else:
        print(f"the twin expects that in week {r['ahead']:.1f}, {r['ahead'] - now:.1f} weeks from now" + really)


def plot(fig, r, p):
    ax = fig.add_subplot()
    w = np.linspace(0, 24, 200)
    ax.plot(w, temperature(friction(w)), color=pl.MODEL, label="the real joint")
    ax.plot(r["w"], temperature(r["F"]), "o", color=pl.MEASURED, label="the twin, corrected every week")
    a = np.linspace(r["w"][-1], np.clip(r["ahead"], r["w"][-1], 24), 50)
    ax.plot(a, temperature(r["start"] + r["slope"] * a), color=pl.COMMAND, label="the twin runs ahead")
    ax.axhline(p.limit, color=pl.TARGET, label="the limit")
    ax.set_xlabel("week")
    ax.set_ylabel("winding [deg C]")
    ax.legend()


def verify(r, p):
    assert abs(temperature(r["F_max"]) - p.limit) < 1e-9
    assert np.abs(r["F"] - friction(r["w"])).max() < 4 * K * p.noise + 1e-9, "the twin finds the friction"
    assert r["ahead"] > r["w"][-1], "the warning comes before the heat"


EXPERIMENT = Experiment(
    "A twin that predicts", run, report, plot, verify=verify, figsize=(7.0, 4.4),
    params=[
        Param("week", 12, 4, 15, "", "today: the week of the forecast"),
        Param("last", 6, 2, 12, "", "how many weeks the line goes through"),
        Param("limit", 100.0, 95.0, 140.0, "deg C", "the winding's limit"),
        Param("noise", 0.01, 0.0, 0.1, "A", "noise of the current"),
        Param("seed", 2, 0, 99, "", "random seed"),
    ],
    tries=[("--week 5", "asked seven weeks earlier, it already sees the date coming, but not as well"),
           ("--last 2 --seed 12", "a line through only two weeks follows the noise: 3.6 weeks off, "
                                  "against 0.7 with the usual six (--seed 12 alone)"),
           ("--noise 0.05", "five times the noise: the date moves by about a week, and with another --seed "
                            "perhaps the other way")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
