"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
Brakes on a wet road, with a computer that lets go in time, and without: a test that car makers run with hardware in
the loop.

One wheel with a quarter of the car on it. The tire pushes with mu(s) times the load, where the slip s says how much
slower the wheel turns than the car moves:

    m v' = -mu(s) m g,     I w' = mu(s) m g R - brake,     s = (v - w R) / v

Burckhardt's curve for wet asphalt, mu(s) = c1 (1 - exp(-c2 s)) - c3 s, has its peak near 13 % slip. A wheel that
stands (100 %) grips much less, and it can't steer. In the test bench, the brake's computer is real, and everything
else on this page is simulated.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

G, WET = 9.81, (0.857, 33.822, 0.347)


def mu(s, c=WET):
    return c[0] * (1 - np.exp(-c[1] * s)) - c[2] * s


def stop(helps, v0, m=350.0, I=1.2, R=0.3, dt=1e-4, foot=1600.0):
    """The car from v0 to a stop: time, speed, the wheel's speed at its rim, brake torque, way, every 5 ms."""
    v, w, brake, x, out, hold = v0, v0 / R, 0.0, 0.0, [], False
    for k in range(int(20 / dt)):
        s = float(np.clip((v - w * R) / max(v, 0.1), 0, 1))
        if k % 50 == 0:                                         # the brake's computer looks every 5 ms
            out.append((k * dt, v, w * R, brake, x))
            if helps and v > 1.5:
                hold = s > 0.22 or (hold and s > 0.09)  # let go when the wheel slips too much, until it rolls again
            else:
                hold = False
        want = 0.0 if hold else foot
        brake += np.clip(want - brake, -30000 * dt, 12000 * dt)
        f = mu(s) * m * G
        x += v * dt
        v -= f / m * dt
        w = max(0.0, w + (f * R - brake) / I * dt)
        if v < 0.05:
            break
    out.append((k * dt, 0.0, 0.0, brake, x))
    return np.array(out)


def run(v0):
    return {"with": stop(True, v0 / 3.6), "without": stop(False, v0 / 3.6)}


def report(r, p):
    s = np.linspace(0, 1, 2001)
    print(f"the tire grips best at {100 * s[mu(s).argmax()]:.0f} % slip, mu = {mu(s).max():.2f}; "
          f"locked, mu = {mu(1.0):.2f}")
    for name in ("without", "with"):
        z = r[name]
        locked = (z[:-1, 2] < 0.02 * z[:-1, 1]).mean()
        print(f"{name:8s} the computer: {z[-1, 4]:5.1f} m, {z[-1, 0]:.1f} s; "
              f"the wheel stands still for {100 * locked:.0f} % of the time")


def plot(fig, r, p):
    for ax, name in zip(fig.subplots(1, 2, sharey=True), ("without", "with")):
        z = r[name]
        ax.plot(z[:, 4], 3.6 * z[:, 1], color=pl.STATE, label="car")
        ax.plot(z[:, 4], 3.6 * z[:, 2], color=pl.COMMAND, label="wheel")
        ax.set_xlabel("way [m]")
        ax.set_title(name + " the computer")
    ax.legend()
    fig.axes[0].set_ylabel("speed [km/h]")


def verify(r, p):
    v0 = p.v0 / 3.6
    best, locked = mu(np.linspace(0, 1, 2001)).max(), mu(1.0)
    a, b = r["with"][-1, 4], r["without"][-1, 4]
    assert v0**2 / (2 * best * G) < a < b  # nobody stops shorter than with the best grip all the time
    assert abs(b / (v0**2 / (2 * locked * G)) - 1) < 0.05       # a locked wheel: the formula of a sliding block
    z = r["with"]
    assert (z[:-60, 2] > 0.3 * z[:-60, 1]).all()  # with the computer, the wheel never stops while the car is fast


EXPERIMENT = Experiment(
    "Brakes on a wet road", run, report, plot, verify=verify, figsize=(9.0, 3.8),
    params=[Param("v0", 90.0, 30.0, 180.0, "km/h", "the car's speed")],
    tries=[("--v0 130", "faster: twice the way, with and without")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
