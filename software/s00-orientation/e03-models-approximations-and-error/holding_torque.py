"""Robotics from the Ground Up - Episode 0.3, "Models, Approximations and Error"
Worked task: the torque needed to hold 1 kg at 0.5 m, and why a real motor needs more.

The first model: a point mass m held at distance r by a weightless arm, at rest, the arm at an
angle phi above the horizontal:

    tau = m g r cos(phi)          1 kg * 9.81 m/s^2 * 0.5 m = 4.905 N m with the arm horizontal

Each assumption of that model hides a reason the real motor needs more:

    the arm has weight      tau_arm = m_arm g (r / 2) cos(phi)        (a uniform arm, its centre at r / 2)
    it must accelerate      tau_acc = (m r^2 + m_arm r^2 / 3) alpha   (inertia of the mass and the arm)
    gears lose torque       tau_joint / eta                           (eta: the gearbox's efficiency)
    models are wrong        times a safety factor

and through a gearbox of ratio n the motor's own shaft needs tau / n. Orders of magnitude: a kilogram
weighs about 10 N, so a kilogram at half a metre is about 5 N m.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

G = 9.81  # m/s^2


def run(m, r, phi, m_arm, alpha, eta, safety, n):
    c = np.cos(np.radians(phi))
    load = m * G * r * c
    arm = m_arm * G * (r / 2) * c
    inertia = m * r ** 2 + m_arm * r ** 2 / 3
    acc = inertia * alpha
    joint = load + arm + acc
    gearbox = joint / eta
    total = gearbox * safety
    return {"load": load, "arm": arm, "inertia": inertia, "acc": acc, "joint": joint, "gearbox": gearbox,
            "total": total, "motor": total / n}


def report(t, p):
    print(f"holding {p.m:g} kg at {p.r:g} m, the arm at {p.phi:g} deg above the horizontal:")
    print(f"  tau = m g r cos(phi) = {p.m:g} * {G} * {p.r:g} * {np.cos(np.radians(p.phi)):.3f} = "
          f"{t['load']:.3f} N m")
    print("\nwhy a real motor needs more:")
    print(f"  + the arm's own weight ({p.m_arm:g} kg, its centre at {p.r / 2:g} m)   {t['arm']:8.3f} N m")
    print(f"  + accelerating at {p.alpha:g} rad/s^2 (I = {t['inertia']:.3f} kg m^2)        {t['acc']:8.3f} N m")
    print(f"  = at the joint                                         {t['joint']:8.3f} N m")
    print(f"  / gearbox efficiency {p.eta:g}                              {t['gearbox']:8.3f} N m")
    print(f"  x safety factor {p.safety:g}                                   {t['total']:8.3f} N m")
    times = f" ({t['total'] / t['load']:.1f} times the first estimate)" if t["load"] > 1e-6 else ""
    print(f"\nthrough a {p.n:g}:1 gearbox, the motor's own shaft needs {t['motor']:.4f} N m{times}")


def plot(fig, t, p):
    ax1, ax2 = fig.subplots(1, 2, width_ratios=[1.4, 1])
    steps = [("hold the mass", t["load"]), ("+ arm weight", t["arm"]), ("+ acceleration", t["acc"]),
             ("/ efficiency", t["gearbox"] - t["joint"]), ("x safety", t["total"] - t["gearbox"])]
    bottom = 0.0
    for i, (label, value) in enumerate(steps):
        ax1.bar(i, value, bottom=bottom, color=[pl.STATE, pl.MODEL, pl.COMMAND, pl.EXTRA[0], pl.TARGET][i])
        ax1.text(i, bottom + value, f"{bottom + value:.2f}", ha="center", va="bottom", fontsize=8)
        bottom += value
    ax1.set_xticks(range(len(steps)), [s[0] for s in steps], rotation=20)
    ax1.set_ylabel("torque at the joint [N m]")
    ax1.set_title(f"from {t['load']:.2f} N m to {t['total']:.2f} N m")
    phi = np.linspace(-90, 90, 181)
    ax2.plot(phi, p.m * G * p.r * np.cos(np.radians(phi)), color=pl.STATE)
    ax2.plot(p.phi, t["load"], "o", color=pl.TARGET)
    ax2.set_xlabel("arm angle above the horizontal [deg]")
    ax2.set_ylabel("torque to hold the mass [N m]")
    ax2.set_title("the worst case: the arm horizontal")


def verify(t, p):
    """The worked task: 1 kg at 0.5 m needs 4.905 N m, about 4.9 N m."""
    assert abs(t["load"] - 4.905) < 1e-9


EXPERIMENT = Experiment(
    "Holding a kilogram at half a metre", run, report, plot, verify=verify, figsize=(10.0, 5.0),
    params=[
        Param("m", 1.0, 0.0, 5.0, "kg", "mass held"),
        Param("r", 0.5, 0.05, 1.0, "m", "distance from the joint"),
        Param("phi", 0.0, -90.0, 90.0, "deg", "arm angle above the horizontal"),
        Param("m_arm", 0.3, 0.0, 2.0, "kg", "mass of the arm itself"),
        Param("alpha", 5.0, 0.0, 30.0, "rad/s^2", "angular acceleration the arm must reach"),
        Param("eta", 0.7, 0.3, 1.0, "", "gearbox efficiency"),
        Param("safety", 1.5, 1.0, 3.0, "", "safety factor"),
        Param("n", 100.0, 1.0, 500.0, "", "gear ratio"),
    ],
    tries=[
        ("--m_arm 0 --alpha 0 --eta 1 --safety 1", "the first model alone: 4.905 N m, and every reason removed"),
        ("--phi 60", "the arm raised 60 deg: half the torque, since cos 60 deg = 0.5"),
        ("--alpha 20", "a fast arm: accelerating the load can need more torque than holding it"),
        ("--r 1", "twice the distance: twice the holding torque, but four times the inertia"),
        ("--n 20", "a smaller gear ratio: the motor shaft needs five times more torque than with 100:1"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
