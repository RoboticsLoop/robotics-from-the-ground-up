"""Robotics from the Ground Up - Episode 0.4, "The Mathematics of Robotics"
Differentiating multiplies noise, integrating accumulates bias: an encoder and an accelerometer on the same cart.

A cart moves along a track. Its wheel (radius r_w) turns an encoder that counts cpr steps per turn, so the
position it reports is rounded down to whole counts of q = 2 pi r_w / cpr. Every dt the robot reads it:

    x_k = q floor(x(t_k) / q)                   position from the encoder
    v_k = (x_k - x_{k-1}) / dt                  velocity: a backward difference
    a_k = (v_k - v_{k-1}) / dt                  acceleration: the difference of the differences

Each difference divides by dt, so an error of one count becomes q / dt in velocity and q / dt^2 in
acceleration: sampling faster makes the derivatives noisier, not better. A moving average over the last
w velocities trades noise for lag (it is (w - 1) dt / 2 late).

Integration is the opposite: it accumulates. An accelerometer reads a(t) + bias + noise; integrated
twice, its bias grows into a position error bias t^2 / 2, and its noise into a slow random walk.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def motion(t, profile, a_max, v_max):
    """True position, velocity and acceleration of the cart."""
    if profile == "sine":
        w = a_max / v_max                       # x = A sin(w t) with peak speed v_max and peak acceleration a_max
        A = v_max / w
        return A * np.sin(w * t), A * w * np.cos(w * t), -A * w ** 2 * np.sin(w * t)
    t1 = v_max / a_max                          # trapezoid: accelerate for t1, cruise for 2 s, brake for t1
    t2 = t1 + 2.0
    t3 = t2 + t1
    a = np.where(t < t1, a_max, np.where(t < t2, 0.0, np.where(t < t3, -a_max, 0.0)))
    v = np.where(t < t1, a_max * t, np.where(t < t2, v_max, np.where(t < t3, v_max - a_max * (t - t2), 0.0)))
    x1, x2 = 0.5 * a_max * t1 ** 2, 0.5 * a_max * t1 ** 2 + v_max * 2.0
    x = np.where(t < t1, 0.5 * a_max * t ** 2,
                 np.where(t < t2, x1 + v_max * (t - t1),
                          np.where(t < t3, x2 + v_max * (t - t2) - 0.5 * a_max * (t - t2) ** 2,
                                   x2 + 0.5 * v_max * t1)))
    return x, v, a


def moving_average(v, w):
    """Mean of the last w values (fewer at the start): what a robot can compute as data arrive."""
    c = np.cumsum(np.insert(v, 0, 0.0))
    k = np.arange(1, v.size + 1)
    n = np.minimum(k, w)
    return (c[k] - c[k - n]) / n


def run(dt, cpr, r_w, window, profile, a_max, v_max, t_end, accel_bias, accel_noise, seed):
    t = np.arange(0.0, t_end + 1e-12, dt)
    x, v, a = motion(t, profile, a_max, v_max)
    q = 2 * np.pi * r_w / cpr
    x_enc = q * np.floor(x / q + 1e-9)
    v_hat = np.diff(x_enc, prepend=x_enc[0]) / dt
    v_f = moving_average(v_hat, window)
    a_hat = np.diff(v_f, prepend=v_f[0]) / dt
    rng = np.random.default_rng(seed)
    a_meas = a + accel_bias + accel_noise * rng.normal(size=t.size)
    v_int = v[0] + np.concatenate([[0.0], np.cumsum(a_meas[:-1]) * dt])   # integrate twice (Euler),
    x_int = x[0] + np.concatenate([[0.0], np.cumsum(v_int[:-1]) * dt])    # from the true start
    rms = lambda e: float(np.sqrt(np.mean(e[2:] ** 2)))                 # skip the start-up samples
    return {"t": t, "x": x, "v": v, "a": a, "q": q, "x_enc": x_enc, "v_hat": v_hat, "v_f": v_f, "a_hat": a_hat,
            "x_int": x_int, "err_x": rms(x_enc - x), "err_v": rms(v_f - v), "err_a": rms(a_hat - a)}


def report(r, p):
    print(f"encoder: {p.cpr} counts per wheel turn, wheel radius {1000 * p.r_w:g} mm  ->  "
          f"one count = {1000 * r['q']:.3f} mm")
    print(f"sampled every dt = {p.dt:g} s, velocity averaged over the last {p.window} samples")
    print(f"RMS error  position {1000 * r['err_x']:.3f} mm   velocity {1000 * r['err_v']:.1f} mm/s   "
          f"acceleration {r['err_a']:.3f} m/s^2   (true peak {p.a_max:g} m/s^2)")
    print(f"one count is {1000 * r['q'] / p.dt:.1f} mm/s of velocity and {r['q'] / p.dt ** 2:.2f} m/s^2 of "
          f"acceleration: each difference divides by dt, so the noise grows {1 / p.dt:.0f} times, twice")
    if p.window > 1:
        print(f"the average is {(min(p.window, r['t'].size) - 1) * p.dt / 2 * 1000:.0f} ms late")
    print(f"accelerometer integrated twice (bias {p.accel_bias:g} m/s^2, noise {p.accel_noise:g} m/s^2): "
          f"position off by {1000 * abs(r['x_int'][-1] - r['x'][-1]):.0f} mm after {r['t'][-1]:g} s "
          f"(bias alone: {1000 * 0.5 * p.accel_bias * r['t'][-1] ** 2:.0f} mm)")


def plot(fig, r, p):
    axs = fig.subplots(4, 1, sharex=True)
    t = r["t"]
    axs[0].plot(t, r["x"], color=pl.STATE, label="true")
    axs[0].step(t, r["x_enc"], where="post", color=pl.MEASURED, lw=1, label="encoder")
    axs[0].plot(t, r["x_int"], color=pl.COMMAND, lw=1, label="accelerometer, integrated twice")
    axs[0].set_ylabel("x [m]")
    axs[0].legend(fontsize=8, loc="upper left")
    axs[1].plot(t, r["v_hat"], color=pl.MEASURED, lw=0.6, alpha=0.6, label="difference")
    if p.window > 1:
        axs[1].plot(t, r["v_f"], color=pl.COMMAND, lw=1.2, label=f"average of {p.window}")
    axs[1].plot(t, r["v"], color=pl.STATE, label="true")
    axs[1].set_ylabel("v [m/s]")
    axs[1].legend(fontsize=8, loc="upper right")
    axs[2].plot(t, r["a_hat"], color=pl.MEASURED, lw=0.6, label="difference of differences")
    axs[2].plot(t, r["a"], color=pl.STATE, label="true")
    axs[2].set_ylabel("a [m/s^2]")
    axs[2].legend(fontsize=8, loc="upper right")
    axs[3].plot(t, 1000 * (r["x_int"] - r["x"]), color=pl.COMMAND)
    axs[3].set_ylabel("drift [mm]")
    axs[3].set_xlabel("time [s]")
    axs[0].set_title(f"one count = {1000 * r['q']:.3f} mm; RMS error of the acceleration: {r['err_a']:.2f} m/s^2")


def verify(r, p):
    """The default case: one count is 0.175 mm, the acceleration noise is several times the true peak."""
    assert abs(r["q"] - 2 * np.pi * 0.04 / 1440) < 1e-12
    assert r["err_a"] > 2 * p.a_max


EXPERIMENT = Experiment(
    "Differentiating encoder data: the noise explodes", run, report, plot, verify=verify, figsize=(9.0, 9.0),
    params=[
        Param("dt", 0.01, 0.001, 0.1, "s", "sampling period"),
        Param("cpr", 1440, 16, 8192, "", "encoder counts per wheel turn"),
        Param("r_w", 0.04, 0.01, 0.1, "m", "wheel radius"),
        Param("window", 1, 1, 50, "", "average the last w velocity estimates"),
        Param("profile", "trapezoid", choices=["trapezoid", "sine"], help="the cart's motion"),
        Param("a_max", 0.5, 0.05, 3.0, "m/s^2", "peak acceleration"),
        Param("v_max", 0.5, 0.05, 2.0, "m/s", "peak speed"),
        Param("t_end", 4.0, 1.0, 20.0, "s", "duration"),
        Param("accel_bias", 0.02, 0.0, 0.2, "m/s^2", "accelerometer bias"),
        Param("accel_noise", 0.05, 0.0, 0.5, "m/s^2", "accelerometer noise (standard deviation)"),
        Param("seed", 1, 1, 100, "", "random seed of the accelerometer noise"),
    ],
    tries=[
        ("--dt 0.001", "sample ten times faster: velocity and acceleration get much noisier, not better"),
        ("--dt 0.05", "sample five times slower: smoother derivatives, but they miss quick changes"),
        ("--window 10", "average the last 10 velocities: the acceleration is far quieter, but the velocity is "
                        "45 ms late, so its error grows while the speed changes"),
        ("--cpr 8192", "a finer encoder: smaller counts, so quieter derivatives"),
        ("--profile sine", "a back-and-forth motion: the derivatives of a sine are cosines and sines"),
        ("--accel_bias 0.1 --accel_noise 0", "a bias of 0.1 m/s^2 integrated twice: 0.8 m off after 4 s"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
