"""Robotics from the Ground Up - Episode 0.6, "The Map of Physics for Robotics"
How long can a joint give more than its rated torque? Until its winding is too hot.

The copper heats with the square of the torque. The heat first fills the winding, which is small, and then leaks
into the housing, which is large, and from there into the air:

    C_w dT_w/dt = P - (T_w - T_h) / R_wh             P = P_1 (torque / rated)^2 (1 + 0.0039 (T_w - 25))
    C_h dT_h/dt = (T_w - T_h) / R_wh - (T_h - T_air) / R_ha

(warm copper has more resistance, so it heats faster still). The rated torque is the one that the motor can give
forever: its winding ends exactly at the limit. The defaults are those of a brushless motor of 100 W and 40 mm.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.dynamics import rk4
from rfgu.experiment import Experiment, Param

ALPHA = 0.0039                                                           # copper: resistance per kelvin


def heat(torque, before, R_wh, R_ha, tau_w, tau_h, T_max, T_air, t_end, dt):
    """Winding and housing temperature after `before` times the rated torque has been on for a long time."""
    P1 = (T_max - T_air) / (R_wh + R_ha) / (1 + ALPHA * (T_max - 25))   # the rated losses, at 25 deg C
    C_w, C_h = tau_w / R_wh, tau_h / R_ha

    def loss(r, T):
        return P1 * r * r * (1 + ALPHA * (T - 25))

    T = T_air                                                            # the state it starts from: loss = flow
    for _ in range(200):
        T = T_air + loss(before, T) * (R_wh + R_ha)
    x = np.array([T, T_air + loss(before, T) * R_ha])

    def f(x, r, t):
        out = (x[0] - x[1]) / R_wh
        return np.array([(loss(r, x[0]) - out) / C_w, (out - (x[1] - T_air) / R_ha) / C_h])

    X = [x]
    for _ in range(int(round(t_end / dt))):
        X.append(rk4(f, X[-1], torque, 0.0, dt))
        if X[-1][0] > 4 * T_max:                                         # burnt long ago: hotter copper heats faster still
            break
    return np.arange(len(X)) * dt, np.array(X)


def run(torque, before, R_wh, R_ha, tau_w, tau_h, T_max, T_air, t_end, dt):
    t, X = heat(torque, before, R_wh, R_ha, tau_w, tau_h, T_max, T_air, t_end, dt)
    hot = np.where(X[:, 0] > T_max + 1e-6)[0]
    return {"t": t, "T_w": X[:, 0], "T_h": X[:, 1], "t_hot": float(t[hot[0]]) if len(hot) else None,
            "lost": (T_max - T_air) / (R_wh + R_ha)}


def report(r, p):
    print(f"{p.torque:g} times the rated torque, from a winding at {r['T_w'][0]:.0f} deg C")
    print(f"the rated torque makes {r['lost']:.1f} W of heat, as much as this motor can get rid of")
    if r["t_hot"] is None:
        print(f"after {p.t_end:g} s the winding is at {r['T_w'][-1]:.0f} deg C, within its limit of {p.T_max:g}")
    else:
        T = r["T_h"][int(np.argmin(abs(r["t"] - r["t_hot"])))]
        feels = "cool" if T < 30 else "barely warm" if T < 42 else "hot" if T < 50 else "too hot to touch"
        print(f"the winding reaches {p.T_max:g} deg C after {r['t_hot']:.{0 if r['t_hot'] >= 10 else 1}f} s")
        print(f"the housing is at {T:.0f} deg C then: from outside, the motor feels {feels}")


def plot(fig, r, p):
    ax = fig.add_subplot()
    ax.plot(r["t"], r["T_w"], color=pl.COMMAND, label="winding")
    ax.plot(r["t"], r["T_h"], color=pl.STATE, label="housing")
    ax.axhline(p.T_max, color=pl.TARGET, ls="--", label="limit")
    ax.set_ylim(top=np.clip(1.05 * r["T_w"].max(), 1.1 * p.T_max, 2 * p.T_max))      # a burnt winding leaves the picture
    ax.set_xlabel("time [s]")
    ax.set_ylabel("temperature [deg C]")
    ax.legend(fontsize=8)


def verify(r, p):
    assert 25 < r["t_hot"] < 45


EXPERIMENT = Experiment(
    "More than the rated torque, but not for long", run, report, plot, verify=verify, figsize=(8.0, 4.4),
    params=[
        Param("torque", 3.0, 0.1, 6.0, "x rated", "the torque now"),
        Param("before", 0.0, 0.0, 1.0, "x rated", "the torque before, for a long time"),
        Param("R_wh", 1.35, 0.1, 10.0, "K/W", "thermal resistance from the winding to the housing"),
        Param("R_ha", 7.17, 0.5, 30.0, "K/W", "from the housing to the air"),
        Param("tau_w", 25.8, 2.0, 100.0, "s", "time constant of the winding"),
        Param("tau_h", 1400.0, 100.0, 4000.0, "s", "time constant of the housing"),
        Param("T_max", 155.0, 80.0, 220.0, "deg C", "what the winding's insulation can take"),
        Param("T_air", 25.0, -20.0, 60.0, "deg C", "the air"),
        Param("t_end", 60.0, 10.0, 7200.0, "s", "how long to simulate"),
        Param("dt", 0.05, 0.01, 1.0, "s", "integration step"),
    ],
    tries=[
        ("--before 0.9", "a joint that has worked near its rating: only a few seconds are left"),
        ("--torque 1 --t_end 7200 --dt 0.5", "the rated torque: two hours, and the winding is still within its limit"),
        ("--R_ha 2.5 --torque 1 --t_end 7200 --dt 0.5", "bolted to a metal arm, the motor gets rid of twice the heat: "
                                                        "its rated torque itself is half as large again"),
        ("--torque 5", "five times: only 9 seconds, and the housing has hardly noticed"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
