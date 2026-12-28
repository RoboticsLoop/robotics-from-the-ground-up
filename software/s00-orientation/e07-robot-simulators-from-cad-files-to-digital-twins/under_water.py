"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
A ball that floats at rest in water gets a push. Why does it start so slowly?

To move, the ball has to push the water around it out of the way, and that water has mass, too. For a ball it acts
like an additional mass of half the water that the ball displaces. A ball that neither sinks nor rises weighs as much
as that water, so

    (m + m/2) v' = F - 1/2 rho c A v |v|          and it starts with F / (1.5 m): two thirds of F / m

The half comes from the flow around a ball without friction, v_r = V (R/r)^3 cos(q), v_q = V/2 (R/r)^3 sin(q): its
kinetic energy is the one of that much water. verify() adds it up, ring by ring.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

RHO, DRAG = 1000.0, 0.47


def push(F, R, t_end, added=True, dt=0.001):
    m, A = RHO * 4 / 3 * np.pi * R**3, np.pi * R**2
    M = 1.5 * m if added else m
    x, v, out = 0.0, 0.0, []
    for k in range(int(round(t_end / dt)) + 1):
        a = (F - 0.5 * RHO * DRAG * A * v * abs(v)) / M
        out.append((k * dt, x, v, a))
        mid = v + dt / 2 * a
        v += dt * (F - 0.5 * RHO * DRAG * A * mid * abs(mid)) / M
        x += dt * mid
    return np.array(out)


def run(F, R, t_end):
    R = R / 100
    return {"water": push(F, R, t_end), "without": push(F, R, t_end, added=False), "m": RHO * 4 / 3 * np.pi * R**3}


def report(r, p):
    a, b = r["water"], r["without"]
    print(f"a ball with a radius of {p.R:g} cm that floats at rest: {r['m']:.1f} kg; "
          f"{r['m'] / 2:.1f} kg of water come along")
    print(f"it starts with {a[0, 3]:.3f} m/s^2 instead of {b[0, 3]:.3f}: {a[0, 3] / b[0, 3]:.3f} of it")
    k = np.searchsorted(a[:, 0], 1.0)
    print(f"after 1 s it has moved {100 * a[k, 1]:.1f} cm, and without that water it would be {100 * b[k, 1]:.1f} cm")
    last = np.sqrt(2 * p.F / (RHO * DRAG * np.pi * (p.R / 100) ** 2))
    print(f"in the end both have the same speed, because drag doesn't care about mass: {last:.2f} m/s")


def plot(fig, r, p):
    ax = fig.subplots()
    ax.plot(r["water"][:, 0], r["water"][:, 2], color=pl.STATE, label="in water")
    ax.plot(r["without"][:, 0], r["without"][:, 2], color=pl.MODEL, ls="--", label="without the added mass")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("speed [m/s]")
    ax.legend()


def verify(r, p):
    R, V = p.R / 100, 1.0
    s = np.linspace(0, 1, 4001)[1:]                              # r = R / s: from the ball's surface to far away
    s = (s[1:] + s[:-1]) / 2
    q = (np.arange(400) + 0.5) * np.pi / 400
    S, Q = np.meshgrid(s, q)
    speed2 = V**2 * S**6 * (np.cos(Q) ** 2 + np.sin(Q) ** 2 / 4)
    dV = 2 * np.pi * (R / S) ** 2 * np.sin(Q) * (np.pi / 400) * (R / S**2) * (s[1] - s[0])
    energy = 0.5 * RHO * (speed2 * dV).sum()
    assert abs(2 * energy / V**2 / (r["m"] / 2) - 1) < 2e-3  # the water's energy is that of half the displaced water
    assert abs(r["water"][0, 3] / r["without"][0, 3] - 2 / 3) < 1e-12


EXPERIMENT = Experiment(
    "A push under water", run, report, plot, verify=verify, figsize=(6.4, 4.0),
    params=[
        Param("F", 5.0, 0.5, 50.0, "N", "the push"),
        Param("R", 15.0, 5.0, 40.0, "cm", "the ball's radius"),
        Param("t_end", 8.0, 1.0, 30.0, "s", "simulated time"),
    ],
    tries=[("--F 20", "four times the push: in the end, twice the speed")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
