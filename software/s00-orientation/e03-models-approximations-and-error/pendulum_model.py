"""Robotics from the Ground Up - Episode 0.3, "Models, Approximations and Error"
A pendulum, a simple model of it, and the measurements that tell how good the model is.

The robot: the full equation of a pendulum, with a little friction c,

    theta'' = -(g / L) sin(theta) - c theta'

read by an encoder every dt, with an offset b and noise n_k:

    y_k = theta_k + b + n_k

The simple model leaves the friction out, and says that sin(theta) is theta:

    theta_m'' = -(g / L) theta_m    so    theta_m(t) = theta0 cos(sqrt(g / L) t),    T0 = 2 pi sqrt(L / g)

It is a straight line through the origin where the truth is a sine, so it is excellent for small
swings and wrong for large ones. Without friction, the true period is
T = 4 sqrt(L / g) K(sin^2(theta0 / 2)), with K the complete elliptic integral of the first kind:
it grows with the amplitude theta0, while the model's period does not.

Dimensional analysis: from a mass m [kg], a length L [m] and an acceleration g [m/s^2], the only time
you can make is sqrt(L / g). So the period is sqrt(L / g) times a number that can depend on the
amplitude alone, because an angle has no unit: the model's error does not depend on L, g or m.

Measurement error: the average of N readings is off by about noise / sqrt(N), plus the whole offset b.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ellipk

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

G = 9.81  # m/s^2


def model_period(L, g=G):
    """Period of the simple model: the same for every amplitude."""
    return 2.0 * np.pi * np.sqrt(L / g)


def true_period(L, theta0, g=G):
    """Period of the pendulum without friction, exact, for amplitude theta0 [rad]."""
    return 4.0 * np.sqrt(L / g) * ellipk(np.sin(theta0 / 2.0) ** 2)


def period_error(theta0):
    """How much longer a swing takes than the simple model says: (T - T0) / T0, the same for any L and g."""
    return true_period(1.0, theta0) / model_period(1.0) - 1.0


def sine_error(theta0):
    """How much larger theta is than sin(theta), as a fraction of sin(theta)."""
    return theta0 / np.sin(theta0) - 1.0


def model_angle(L, theta0, t, g=G):
    """The simple model's angle [rad] at time t."""
    return theta0 * np.cos(np.sqrt(g / L) * np.asarray(t))


def simulate(L, c, theta0, t, g=G):
    """The robot's angle [rad] at the times t: the full equation, with friction c."""
    def f(_, s):
        theta, omega = s
        return [omega, -(g / L) * np.sin(theta) - c * omega]

    t = np.asarray(t, dtype=float)
    sol = solve_ivp(f, (0.0, t[-1]), [theta0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12)
    return sol.y[0]


def held_still(noise, bias, N, seed):
    """N readings of a joint that stands still at 0 deg [deg]."""
    return bias + noise * np.random.default_rng(seed).normal(size=N)


def run(theta0, L, g, c, noise, bias, N, dt, t_end, tol, seed):
    th0 = np.radians(theta0)
    t = np.arange(0.0, t_end + 1e-9, dt)
    robot = np.degrees(simulate(L, c, th0, t, g))
    model = np.degrees(model_angle(L, th0, t, g))
    y = robot + bias + noise * np.random.default_rng(seed).normal(size=t.size)
    residual = (y - bias) - model                          # a calibrated sensor: its offset is known
    r0 = residual - residual.mean()
    still = held_still(noise, bias, N, seed)
    return {"t": t, "robot": robot, "model": model, "y": y, "residual": residual,
            "rms": np.sqrt(np.mean(residual ** 2)),
            "alike": np.sum(r0[1:] * r0[:-1]) / max(np.sum(r0 ** 2), 1e-30),    # neighbours: 0 noise, 1 a pattern
            "T0": model_period(L, g), "T": true_period(L, th0, g),
            "limit": brentq(lambda a: period_error(a) - tol / 100.0, 1e-6, np.pi - 1e-9),
            "still": still, "average": still.mean(), "after_30_s": amplitude_after(30.0, L, c, th0, g)}


def amplitude_after(t_late, L, c, theta0, g=G):
    """The last turning point of the robot's swing before t_late [deg]. With so much friction that it only sinks
    back and never turns, the angle that is left."""
    th = np.abs(np.degrees(simulate(L, c, theta0, np.linspace(0.0, t_late, 30001), g)))
    tops = np.flatnonzero((th[1:-1] >= th[:-2]) & (th[1:-1] >= th[2:])) + 1
    return th[tops[-1]] if tops.size else th[-1]


def report(r, p):
    print(f"the simple model's period  T0 = 2 pi sqrt(L/g) = {r['T0']:.4f} s    (sqrt(L/g) = "
          f"{r['T0'] / (2 * np.pi):.4f} s)")
    print(f"at {p.theta0:g} deg, theta is {100 * sine_error(np.radians(p.theta0)):.2f} % larger than sin(theta)")
    print(f"a swing from {p.theta0:g} deg really takes {r['T']:.4f} s (without friction): "
          f"{100 * (r['T'] / r['T0'] - 1):.2f} % longer than the model says")
    print(f"the model's period is within {p.tol:g} % up to {np.degrees(r['limit']):.1f} deg: its range of validity, "
          f"for any length\n")
    print(f"the encoder, the joint held still: one reading scatters by {p.noise:g} deg. The average of {p.N} is off by "
          f"{r['average']:.3f} deg:")
    print(f"  the offset of {p.bias:g} deg is still there, with {abs(r['average'] - p.bias):.3f} deg of noise "
          f"(noise / sqrt(N) = {p.noise / np.sqrt(p.N):.3f} deg)\n")
    print(f"the first {p.t_end:g} s, measurement minus model: {r['rms']:.2f} deg (RMS), against {p.noise:g} deg of noise")
    print(f"  neighbours in this residual are alike by {r['alike']:.2f}: noise alone gives about 0, a pattern "
          f"about 1")
    if p.c > 0:
        print(f"after half a minute, friction has shrunk the robot's swing from {p.theta0:g} to {r['after_30_s']:.1f} deg; "
              f"the model knows no friction")
    else:
        print(f"after half a minute, the robot still swings to {r['after_30_s']:.1f} deg: without friction nothing shrinks it")


def plot(fig, r, p):
    ax = fig.subplots(3, 1, height_ratios=[1.5, 1, 1])
    ax[0].plot(r["t"], r["y"] - p.bias, ".", ms=3, color=pl.MEASURED, label="measured (offset removed)")
    ax[0].plot(r["t"], r["model"], "--", color=pl.MODEL, label="simple model")
    ax[0].set_ylabel("angle [deg]")
    ax[0].set_title(f"released from {p.theta0:g} deg")
    ax[0].set_ylim(top=1.45 * max(p.theta0, np.max(r["y"] - p.bias)))    # room for the legend above the curves
    ax[0].legend(loc="upper right", ncols=2, fontsize=8)
    ax[1].plot(r["t"], r["residual"], ".", ms=3, color=pl.TARGET)
    ax[1].axhspan(-2 * p.noise, 2 * p.noise, color=pl.MEASURED, alpha=0.2, label="noise alone (2 sigma)")
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("residual [deg]")
    ax[1].legend(loc="upper left", fontsize=8)
    amp = np.radians(np.linspace(1, 150, 300))
    ax[2].plot(np.degrees(amp), 100 * period_error(amp), color=pl.STATE)
    ax[2].axhline(p.tol, color=pl.TARGET, ls="--", lw=1, label=f"{p.tol:g} % accepted")
    ax[2].axvspan(0, np.degrees(r["limit"]), color=pl.STATE, alpha=0.15, label="range of validity")
    ax[2].plot(p.theta0, 100 * period_error(np.radians(p.theta0)), "o", color=pl.COMMAND, label="this swing")
    ax[2].set_xlabel("angle of release theta0 [deg]")
    ax[2].set_ylabel("swing too long by [%]")
    ax[2].legend(loc="upper left", fontsize=8)


def verify(r, p):
    """The numbers of the video."""
    d = np.radians
    assert abs(r["T0"] - 2.006) < 5e-4 and abs(np.degrees(r["limit"]) - 22.8) < 0.05
    for angle, sine, swing in ((10, 0.5, 0.2), (30, 4.7, 1.7), (60, 20.9, 7.3), (90, 57.1, 18.0)):
        assert abs(100 * sine_error(d(angle)) - sine) < 0.05 and abs(100 * period_error(d(angle)) - swing) < 0.05
    assert abs(model_period(1.0, 1.62) - 4.94) < 5e-3 and abs(model_period(4.0) - 2 * r["T0"]) < 1e-12
    assert abs(r["after_30_s"] - 44.0) < 0.1
    assert abs(r["average"] - p.bias) < 4 * p.noise / np.sqrt(p.N)                  # four standard deviations
    assert r["alike"] > 0.99 and abs(run(**{**vars(p), "theta0": 10.0})["alike"]) < 0.5
    numeric = simulate(1.0, 0.0, d(60), np.linspace(0, true_period(1.0, d(60)), 3))  # one period later, back again
    assert abs(numeric[-1] - d(60)) < 1e-6


EXPERIMENT = Experiment(
    "A model is a tool with a range of validity", run, report, plot, verify=verify, figsize=(9.0, 8.5),
    params=[
        Param("theta0", 60.0, 1.0, 150.0, "deg", "the angle it is released from"),
        Param("L", 1.0, 0.1, 4.0, "m", "length"),
        Param("g", 9.81, 1.0, 25.0, "m/s^2", "gravity: 9.81 on Earth, 1.62 on the Moon"),
        Param("c", 0.02, 0.0, 1.0, "1/s", "the robot's friction, which the model leaves out"),
        Param("noise", 0.5, 0.0, 5.0, "deg", "noise of one encoder reading (standard deviation)"),
        Param("bias", 2.0, -5.0, 5.0, "deg", "the encoder's offset b"),
        Param("N", 100, 1, 10000, "", "readings averaged with the joint held still"),
        Param("dt", 0.02, 0.005, 0.2, "s", "sampling period of the encoder"),
        Param("t_end", 4.0, 1.0, 30.0, "s", "measured time"),
        Param("tol", 1.0, 0.1, 10.0, "%", "how much error in the period you accept"),
        Param("seed", 1, 1, 100, "", "random seed of the noise"),
    ],
    tries=[
        ("--theta0 10", "a small swing: it takes 0.2 % longer than the model says, and the residual is just noise"),
        ("--theta0 30", "1.7 % longer, and the residual already has a pattern"),
        ("--theta0 120", "a big swing: it really takes 37 % longer, and the model is soon out of step"),
        ("--L 0.25", "a quarter of the length: the period halves, but the model is off by the same 7.3 %"),
        ("--g 1.62", "on the Moon: the model's swing takes 4.9 s instead of 2.0 s"),
        ("--theta0 30 --noise 5", "a noisy encoder hides the model's error: the residual looks like noise again"),
        ("--N 10000", "a hundred times more readings: ten times less noise in the average, and the same offset"),
        ("--tol 5", "accept 5 % of error, and the simple model is good enough up to 50 deg"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
