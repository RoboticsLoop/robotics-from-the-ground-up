"""Robotics from the Ground Up - Episode 0.1, "What Makes a Machine a Robot?"
Experiments with the loop of video_code.py: the same three lines, with settings to change, figures and sliders.

    sense:  y_k = x_k + n_k                    (n_k: sensor noise, zero by default)
    think:  u_k = K_p (x_d - y_k)              (feedback)    or  u_k = u_plan (open loop)
    act:    x_{k+1} = x_k + eta * u_k * dt     (eta: fraction of the commanded speed delivered)

With a perfect sensor the error e_k = x_d - x_k shrinks by the factor r = 1 - eta K_p dt every tick,
so the loop converges if and only if 0 < eta K_p dt < 2. The open-loop plan drives at 0.5 m/s for
4 s and never looks at the sensor.

--realtime keeps the loop in step with the physical world, one pass per tick, the way a real-time
controller does: each pass waits for the next tick of a clock, so the loop's own run time never
stretches the tick. --realtime sleep ends each pass with sleep(dt), as the video's code does: each
pass then lasts dt plus its own run time, and the loop falls slowly behind the clock.
"""

import math
import random
import time

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param
from rfgu.realtime import Clock


def plan(t):
    """The open-loop plan: 0.5 m/s for 4 s, which would be 2 m if the wheels were perfect."""
    return 0.5 if t < 4.0 - 1e-9 else 0.0


def loop(x_d, k_p, eta, dt, t_end, noise=0.0, seed=1, open_loop=False, realtime=None):
    """The loop of video_code.py, with noise, the open-loop plan and a record of every tick."""
    rng = random.Random(seed)
    clock = Clock(dt, realtime)
    x, t_, x_, y_, u_ = 0.0, [], [], [], []
    for k in range(round(t_end / dt) + 1):
        t = k * dt
        y = x + rng.gauss(0.0, noise)                         # SENSE
        u = plan(t) if open_loop else k_p * (x_d - y)         # THINK
        t_.append(t), x_.append(x), y_.append(y), u_.append(u)
        x = x + eta * u * dt                                  # ACT
        clock.wait()                                          # wait for the next tick, with --realtime
    return t_, x_, y_, u_


def ticks_to_within(tol, e0, r):
    """The smallest k with |e0| |r|^k < tol (requires |r| < 1)."""
    return math.ceil(math.log(tol / abs(e0)) / math.log(abs(r))) if r else 1


def run(x_d, k_p, eta, dt, t_end, noise, seed, realtime=None):
    start = time.perf_counter()
    t, x, y, u = loop(x_d, k_p, eta, dt, t_end, noise, seed, realtime=realtime)
    took = time.perf_counter() - start
    _, x_open, _, _ = loop(x_d, k_p, eta, dt, t_end, open_loop=True)
    return {"t": t, "x": x, "y": y, "u": u, "x_open": x_open, "r": 1 - eta * k_p * dt, "took": took}


def verdict(r):
    if 0 <= r < 1:
        return "smooth"
    if -1 < r < 0:
        return "overshoots, then settles"
    if r == 1:
        return "no correction: the error stays"
    if abs(r + 1) < 1e-9:
        return "jumps from one side to the other forever, neither closer nor farther"
    return "UNSTABLE"


def report(res, p):
    r, t, x, u = res["r"], res["t"], res["x"], res["u"]
    print(f"r = 1 - eta*K_p*dt = 1 - {p.eta}*{p.k_p}*{p.dt} = {r:.4f}  ->  {verdict(r)}")
    if abs(r) < 1 - 1e-9:
        k = ticks_to_within(0.01, e0=p.x_d, r=r)
        print(f"error below 1 cm after {k} ticks = {k * p.dt:.2f} s" + (", if the sensor had no noise" if p.noise > 0 else ""))
    if p.realtime:
        due = len(t) * p.dt
        print(f"in real time ({p.realtime}): {len(t)} passes took {res['took']:.3f} s; the clock's ticks end at {due:.3f} s "
              f"({1000 * (res['took'] - due):+.1f} ms)")
    print(f"\n{'t [s]':>7} {'x feedback [m]':>15} {'x open loop [m]':>16} {'u [m/s]':>9}")
    for i in range(0, len(t), max(1, round(1.0 / p.dt))):
        print(f"{t[i]:7.2f} {x[i]:15.4f} {res['x_open'][i]:16.4f} {u[i]:9.4f}")


def plot(fig, res, p):
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    ax1.axhline(p.x_d, ls="--", color=pl.TARGET, label="target x_d")
    ax1.plot(res["t"], res["x"], "-o", ms=2.5, color=pl.STATE, label="feedback: x")
    ax1.plot(res["t"], res["x_open"], color=pl.MODEL, label="open loop: x")
    if p.noise > 0:
        ax1.plot(res["t"], res["y"], ".", ms=3, color=pl.MEASURED, label="measurement y")
    ax1.set_ylabel("position [m]")
    ax1.set_title(f"r = 1 - eta K_p dt = {res['r']:.3f}: {verdict(res['r'])}")
    ax1.legend(loc="lower right")
    ax2.plot(res["t"], res["u"], "-o", ms=2.5, color=pl.COMMAND)
    ax2.set_ylabel("command u [m/s]")
    ax2.set_xlabel("time [s]")


def verify(res, p):
    """The episode's numbers: r = 0.92, error below 1 cm after 64 ticks = 6.40 s, open loop at 1.6 m."""
    assert abs(res["r"] - 0.92) < 1e-12
    assert ticks_to_within(0.01, e0=p.x_d, r=res["r"]) == 64
    assert abs(res["x"][64] - p.x_d) < 0.01 <= abs(res["x"][63] - p.x_d)
    assert abs(res["x_open"][-1] - 1.6) < 1e-9


EXPERIMENT = Experiment(
    "Sense-think-act loop: a cart on a track", run, report, plot, verify=verify, realtime=True,
    params=[
        Param("x_d", 2.0, 0.5, 4.0, "m", "target position"),
        Param("k_p", 1.0, 0.0, 30.0, "1/s", "feedback gain K_p"),
        Param("eta", 0.8, 0.1, 1.5, "", "fraction of the commanded speed the wheels deliver"),
        Param("dt", 0.1, 0.01, 3.0, "s", "loop period"),
        Param("t_end", 8.0, 1.0, 30.0, "s", "simulated time"),
        Param("noise", 0.0, 0.0, 0.2, "m", "sensor noise (standard deviation)"),
        Param("seed", 1, 1, 100, "", "random seed of the noise"),
    ],
    tries=[
        ("--dt 1.5", "r = -0.2: each correction goes too far, so the cart overshoots the target, then settles"),
        ("--dt 2.6", "r = -1.08: every correction is bigger than the error it fixes, and the cart runs away"),
        ("--k_p 20", "a high gain overshoots too: what counts is the product eta K_p dt, not K_p alone"),
        ("--eta 0.5", "weaker wheels: the open-loop plan stops at 1 m, while feedback still reaches 2 m, "
                      "only more slowly"),
        ("--noise 0.05", "a noisy sensor: the commands jump with every reading, and the cart jitters near x_d"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
