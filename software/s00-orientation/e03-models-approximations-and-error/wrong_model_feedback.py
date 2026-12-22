"""Robotics from the Ground Up - Episode 0.3, "Models, Approximations and Error"
A wrong model, and a loop that corrects it: the arm of the worked task has to stay level.

The arm holds a mass m at distance r from its joint; phi is its angle above the level it should keep
(phi_d = 0). The arm itself weighs m_arm, and the joint has viscous friction b:

    I phi'' = tau - (m r + m_arm r / 2) g cos(phi) - b phi',        I = m r^2 + m_arm r^2 / 3

Its model is the simplest one, tau = m g r, which forgets the weight of the arm itself. Three ways to
command the motor:

    the model alone       tau = m g r
    feedback alone        tau = k_p (phi_d - phi)
    both                  tau = m g r + k_p (phi_d - phi)

Where each comes to rest (phi'' = phi' = 0) is where the torque balances the weight, and bisection finds
that angle. The model does most of the work; feedback corrects what the model got wrong. Season 6 (Control) explains how to
choose k_p, and what else a feedback loop needs.
"""

import numpy as np
from scipy.integrate import solve_ivp

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

G = 9.81  # m/s^2
CASES = {"the model alone": (1.0, 0.0), "feedback alone": (0.0, 1.0), "both": (1.0, 1.0)}


def arm(m, r, m_arm, k_p, b, t, model, feedback):
    """The arm's angle [rad] at the times t, from level and at rest; model and feedback are 1 or 0."""
    inertia = m * r ** 2 + m_arm * r ** 2 / 3
    weight = (m * r + m_arm * r / 2) * G

    def f(_, s):
        phi, w = s
        tau = model * m * G * r + feedback * k_p * (0.0 - phi)
        return [w, (tau - weight * np.cos(phi) - b * w) / inertia]

    return solve_ivp(f, (0.0, t[-1]), [0.0, 0.0], method="LSODA", t_eval=t, rtol=1e-9, atol=1e-11).y[0]


def balance(m, r, m_arm, k_p, model, feedback):
    """The angle [rad] where the arm comes to rest: starting from level, it sinks until the torque holds its weight."""
    low, high = -np.pi / 2, 0.0                                         # hanging down, level
    for _ in range(60):
        phi = (low + high) / 2
        if model * m * G * r + feedback * k_p * (0.0 - phi) < (m * r + m_arm * r / 2) * G * np.cos(phi):
            high = phi                                                  # too little torque here: it sinks further
        else:
            low = phi
    return phi


def run(m, r, m_arm, k_p, b, t_end):
    if m == 0 and m_arm == 0:
        raise SystemExit("nothing to hold: give the load or the arm a mass")
    t = np.linspace(0.0, t_end, int(round(t_end / 0.01)) + 1)
    out = {"t": t, "phi": {}, "rest": {}}
    for name, (model, feedback) in CASES.items():
        out["phi"][name] = np.degrees(arm(m, r, m_arm, k_p, b, t, model, feedback))
        out["rest"][name] = np.degrees(balance(m, r, m_arm, k_p, model, feedback))
    return out


def report(r, p):
    print(f"to stay level the arm needs {(p.m * p.r + p.m_arm * p.r / 2) * G:.3f} N m; its model says "
          f"{p.m * G * p.r:.3f} N m")
    for name, rest in r["rest"].items():
        where = "stays level" if abs(rest) < 0.005 else f"comes to rest {abs(rest):.1f} deg {'below' if rest < 0 else 'above'} level"
        print(f"  {name:16s} {where}")


def plot(fig, r, p):
    ax = fig.add_subplot()
    ax.axhline(0.0, color=pl.TARGET, ls="--", lw=1, label="level: where it should stay")
    for (name, phi), color in zip(r["phi"].items(), (pl.MODEL, pl.MEASURED, pl.STATE)):
        ax.plot(r["t"], phi, color=color, label=f"{name}: {r['rest'][name]:.1f} deg")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("angle of the arm [deg]")
    ax.legend(fontsize=9)


def verify(r, p):
    """The numbers of the video: 30, 8 and 1 deg low. The simulated arm comes to rest at the same angles."""
    for name, rest in (("the model alone", -29.6), ("feedback alone", -8.0), ("both", -1.05)):
        assert abs(r["rest"][name] - rest) < 0.05, (name, r["rest"][name])
        late = arm(p.m, p.r, p.m_arm, p.k_p, p.b, np.array([0.0, 60.0]), *CASES[name])[-1]
        assert abs(np.degrees(late) - r["rest"][name]) < 1e-3, (name, np.degrees(late))


EXPERIMENT = Experiment(
    "A wrong model, and a loop that corrects it", run, report, plot, verify=verify, figsize=(9.0, 5.0),
    params=[
        Param("m", 1.0, 0.0, 5.0, "kg", "mass held"),
        Param("r", 0.5, 0.05, 1.0, "m", "distance from the joint"),
        Param("m_arm", 0.3, 0.0, 2.0, "kg", "mass of the arm itself, which the model forgets"),
        Param("k_p", 40.0, 0.0, 400.0, "N m/rad", "feedback gain"),
        Param("b", 3.0, 0.5, 20.0, "N m s/rad", "viscous friction of the joint"),
        Param("t_end", 5.0, 1.0, 20.0, "s", "time shown"),
    ],
    tries=[
        ("--m_arm 0", "the model is right: alone it keeps the arm level, while feedback alone still sinks 7 deg, "
                      "because it only pushes when there is an error"),
        ("--m_arm 1", "an arm as heavy as its load, and a model that doesn't know it: 48 deg low; with feedback, 3.5"),
        ("--k_p 400", "ten times the gain: feedback alone is only 0.8 deg low, but the arm swings before it settles"),
        ("--k_p 10", "a weak loop: alone it is 28 deg low, and with the model's help 4 deg"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
