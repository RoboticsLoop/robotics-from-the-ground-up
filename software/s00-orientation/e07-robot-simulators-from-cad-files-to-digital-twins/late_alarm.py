"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
How late does an ordinary computer wake a program that asked for an alarm every 5 ms?

A robot's joint controller has to run at a fixed rate, say 200 times a second. Here a plain Python loop asks the
operating system to sleep until the next deadline, t_k = t_0 + k T, and measures how late it really wakes up. The
deadlines are absolute, so one late alarm doesn't shift the ones after it. An ordinary system is usually a little late,
and it gives no promise about the worst case, which is the one that a robot feels. Linux with PREEMPT_RT, or a
real-time system on a small chip, gives one.

Your numbers will differ: they depend on the computer, its system, and what else it is doing.
"""

from time import perf_counter, sleep

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def run(rate, seconds):
    T, n = 1 / rate, int(rate * seconds)
    late, t0 = np.empty(n), perf_counter() + 0.01
    for k in range(n):
        due = t0 + k * T
        while (wait := due - perf_counter()) > 0:  # again, if the system wakes us too early
            sleep(wait)
        late[k] = perf_counter() - due
    return {"late": 1000 * late, "period": 1000 * T}


def report(r, p):
    z = r["late"]
    print(f"{len(z)} alarms, one every {r['period']:.1f} ms")
    print(f"late by {np.median(z):.2f} ms (median), {np.percentile(z, 99):.2f} ms (99 of 100 are better), "
          f"{z.max():.2f} ms (the worst)")
    print(f"{(z > r['period'] / 2).sum()} of them came later than half a period")


def plot(fig, r, p):
    ax = fig.add_subplot()
    ax.hist(r["late"], bins=np.linspace(0, max(5, r["late"].max()), 80), color=pl.COMMAND)
    ax.set_yscale("log")
    ax.set_xlabel("how late the alarm came [ms]")
    ax.set_ylabel("alarms")


def verify(r, p):
    assert (r["late"] >= -1e-3).all(), "no alarm comes early"


EXPERIMENT = Experiment(
    "How late is the alarm?", run, report, plot, verify=verify, figsize=(7.0, 4.0),
    params=[
        Param("rate", 200.0, 20.0, 1000.0, "Hz", "alarms per second"),
        Param("seconds", 3.0, 0.5, 10.0, "s", "how long to listen"),
    ],
    tries=[
        ("--rate 1000", "a loop for joint control: now an alarm that comes 1 ms late is a whole period late"),
        ("--seconds 6", "twice as long: the median stays about the same, and the worst one tends to get worse, "
                        "above all while the computer is busy"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
