"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
One scenario, thousands of tests: how much room does our car need when another one cuts in?

road_test.py plays one concrete scenario: a car that is 6 m/s slower starts to change into our lane when it is 26 m
ahead, from middle to middle. Here both numbers run through a range. That's a logical scenario: the distance goes from
15 to 45 m, the speed difference from 0 to 10 m/s. Every pair is one test with the same controller as in road_test.py,
and it passes if the gap between the bumpers never falls below 5 m. All tests run at the same time, as one array.

Why not simply drive? With p deaths per kilometer, n kilometers without one show, with a confidence C, that a car is at
least as safe, once

    1 - (1 - p)^n >= C        so        n = ln(1 - C) / ln(1 - p)
"""

from time import perf_counter

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param
from road_test import CAR, D_0, K_D, K_V
from road_test import run as one_test

DEATHS = 1.09 / (100e6 * 1.609344)  # American roads in 2013: 1.09 deaths per 100 million miles, here per kilometer


def play(close, slower, v, T_gap, brakes=True, takes=3.0, dt=0.01, t_end=30.0):
    """The smallest gap [m] from the moment on when half of the other car is over the marking, for arrays of tests."""
    gap = close - CAR[0]                                        # from bumper to bumper
    ours, other = np.full_like(gap, v), v - slower
    least = np.full_like(gap, np.inf)
    for k in range(int(t_end / dt)):
        seen = k * dt >= takes / 2
        a = np.clip(K_D * (gap - D_0 - T_gap * ours) + K_V * (other - ours), -8, 2) if seen and brakes else 0 * gap
        if seen:
            least = np.minimum(least, gap)
        a = np.where(ours + a * dt < 0, -ours / dt, a)          # a car that stands doesn't roll back
        gap += (other - ours) * dt - a * dt * dt / 2
        ours += a * dt
    return least


def kilometers(confidence, deaths=DEATHS):
    return np.log(1 - confidence) / np.log1p(-deaths)


def run(v_ours, T_gap, n_close, n_slower, confidence):
    close, slower = np.meshgrid(np.linspace(15, 45, int(n_close)), np.linspace(0, 10, int(n_slower)))
    t = perf_counter()
    least = play(close, slower, v_ours, T_gap)
    return {"close": close, "slower": slower, "least": least, "took": perf_counter() - t, "km": kilometers(confidence)}


def line(r, limit=5.0):
    """For every speed difference the distance that is just enough, between two neighboring tests."""
    out = []
    for g, s, y in zip(r["close"], r["slower"], r["least"]):
        k = int(np.argmax(y >= limit))
        if k and y[k] >= limit:
            out.append((s[0], g[k - 1] + (limit - y[k - 1]) / (y[k] - y[k - 1]) * (g[k] - g[k - 1])))
    return np.array(out)


def report(r, p):
    ok = r["least"] >= 5
    print(f"{ok.size} tests in {r['took']:.2f} s: {ok.sum()} passed, {(~ok).sum()} failed")
    for s, g in line(r)[:: max(1, len(line(r)) // 5)]:
        print(f"  a car that is {s:5.2f} m/s slower needs {g:4.1f} m")
    again = (np.diff(ok.astype(int), axis=1) < 0).any(axis=1)
    if again.any():
        print(f"with even more room, some of them fail again (from {r['slower'][again, 0].min():.2f} m/s on): "
              "our car speeds up to close the gap, and comes too close")
    print(f"to show on the road, with {100 * p.confidence:g} % confidence, that a car drives at least as safely as "
          f"people do: {r['km'] / 1e6:.1f} million km without a deadly accident")
    print(f"100 cars, day and night, at 40.2 km/h: {r['km'] / 100 / 40.2336 / 8760:.1f} years")


def plot(fig, r, p):
    ax = fig.subplots()
    ax.pcolormesh(r["close"], r["slower"], r["least"] >= 5, cmap="RdYlGn", alpha=0.6, shading="nearest")
    z = line(r)
    ax.plot(z[:, 1], z[:, 0], color=pl.MODEL, lw=2)
    ax.set_xlabel("distance when the other car starts to change lanes [m]")
    ax.set_ylabel("how much slower it is [m/s]")
    ax.set_title("green: passed, red: failed")


def verify(r, p):
    # the two tests of the video, played by road_test.py from its files, give the same smallest gaps
    for close, passed in ((26.0, True), (18.0, False)):
        z = one_test(True, 0.6, close, 20.0, 12.0)["z"]
        z = z[z[:, 7] > 0]
        mine = play(np.array([close]), np.array([6.0]), 20.0, 0.6, t_end=12.0)[0]
        assert abs(z[:, 5].min() - mine) < 0.08 and (mine >= 5) == passed, (z[:, 5].min(), mine)
    # a second program, with an adaptive step, finds the same smallest gaps
    from scipy.integrate import solve_ivp
    rng = np.random.default_rng(0)
    for _ in range(12):
        i, j = rng.integers(r["close"].shape[0]), rng.integers(r["close"].shape[1])
        g0, s = r["close"][i, j] - CAR[0], r["slower"][i, j]
        def rhs(t, x):
            closing = p.v_ours - s - x[1]
            return [closing, np.clip(K_D * (x[0] - D_0 - p.T_gap * x[1]) + K_V * closing, -8, 2)]
        z = solve_ivp(rhs, (0, 28.5), [g0 - 1.5 * s, p.v_ours], max_step=0.02, rtol=1e-8)
        assert abs(z.y[0].min() - r["least"][i, j]) < 0.05
    assert np.all(np.diff(line(r)[:, 1]) > 0)  # the slower the other car, the more room
    assert abs(1 - (1 - DEATHS) ** r["km"] - p.confidence) < 1e-6


EXPERIMENT = Experiment(
    "Thousands of cut-ins", run, report, plot, verify=verify, figsize=(7.0, 4.4),
    params=[
        Param("v_ours", 20.0, 12.0, 30.0, "m/s", "our speed"),
        Param("T_gap", 0.6, 0.2, 2.5, "s", "the time that our car keeps to the one ahead"),
        Param("n_close", 61, 11, 301, "", "distances from 15 to 45 m"),
        Param("n_slower", 41, 5, 101, "", "speed differences from 0 to 10 m/s"),
        Param("confidence", 0.95, 0.5, 0.999, "", "how sure the kilometers on the road should make us"),
    ],
    tries=[("--T_gap 1.5", "a more careful controller brakes harder at once, and needs a little less room"),
           ("--confidence 0.99", "surer: half as many kilometers again")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
