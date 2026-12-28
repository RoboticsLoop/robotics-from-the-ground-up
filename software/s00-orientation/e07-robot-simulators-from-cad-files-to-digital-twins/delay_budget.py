"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
How much delay does a balancing robot survive? Spend it stage by stage, from model to hardware in the loop.

The robot: two wheels under a mass on a rod of length L. Its motors, strong enough here, set the acceleration a of the
axle, and the controller asks for a = L u from the tilt theta and its rate:

    L theta'' = g sin(theta) - a cos(theta)        u = K_p theta + K_d theta'

Near the upright that is theta'' = (g / L) theta - u, so the open loop is L(s) = (K_p + K_d s) / (s^2 - g / L). At its
crossover w, where |L| = 1, its phase lies phi = atan(K_d w / K_p) above -180 degrees. A delay tau turns it back by
w tau, so the loop survives

    tau < phi / w        the phase margin over the crossover frequency (the proof: Season 6)

The controller runs every T: holding each command for T delays it by T / 2 on average. What it answers reaches the
motors after a time of its own, the sum of everything on the way. A little past the limit the robot of the video rocks
and never comes to rest; further past it, it falls. The limit is the one of small tilts: from a large one, a robot may
fall with less delay.
"""

import numpy as np

from rfgu.experiment import Experiment, Param

G = 9.81       # m/s^2
DOWN = 60.0    # deg: here the robot lies on the floor


def gains(w_n, zeta, L):
    """Poles at w_n with damping zeta: s^2 + K_d s + (K_p - g / L) = s^2 + 2 zeta w_n s + w_n^2."""
    return G / L + w_n**2, 2 * zeta * w_n


def margin(K_p, K_d, L):
    """Crossover [rad/s], phase margin [rad] and the delay that the loop survives [s]."""
    a = G / L                                          # |K_p + j K_d w| = w^2 + a, squared: an equation for w^2
    B, C = 2 * a - K_d**2, a**2 - K_p**2
    w = np.sqrt((-B + np.sqrt(B * B - 4 * C)) / 2)
    phi = np.arctan2(K_d * w, K_p)
    return w, phi, phi / w


def balance(K_p, K_d, L, tau, T, theta0, t_end, h=0.0005):
    """Rows of t, tilt, axle's place, command. The controller samples every T [s] (0: always), answers tau later."""
    n, hold, late = int(round(t_end / h)), max(1, int(round(T / h))), int(round(tau / h))
    # the speed at the start that leaves the robot standing still at the end; the tilt doesn't feel a steady speed
    I = K_d * theta0 / (K_p - G / L)
    th, om, x, v, u = theta0, 0.0, 0.0, -L * (K_p * I - K_d * theta0), 0.0
    queue, out = {}, np.empty((n + 1, 4))
    for k in range(n + 1):
        out[k] = k * h, th, x, u
        if abs(th) > np.radians(DOWN):
            return out[: k + 1]
        if k % hold == 0:
            queue[k + late] = K_p * th + K_d * om       # sampled now, felt later
        u = queue.pop(k, u)

        def f(th, om):
            return om, (G * np.sin(th) - L * u * np.cos(th)) / L

        a1 = f(th, om)
        a2 = f(th + h / 2 * a1[0], om + h / 2 * a1[1])
        a3 = f(th + h / 2 * a2[0], om + h / 2 * a2[1])
        a4 = f(th + h * a3[0], om + h * a3[1])
        th += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
        om += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
        x, v = x + h * v + h * h * L * u / 2, v + h * L * u
    if verdict(out) == "stands":                        # the sampling leaves a slow drift: start that much slower
        out[:, 2] -= out[:, 0] * v
    return out


def verdict(z):
    """What the robot does, from its largest tilt in the last second and in the one before."""
    if abs(z[-1, 1]) > np.radians(DOWN):
        return f"falls after {z[-1, 0]:.1f} s"
    ago, tilt = z[-1, 0] - z[:, 0], np.degrees(np.abs(z[:, 1]))
    last, before = tilt[ago < 1].max(), tilt[(ago >= 1) & (ago < 2)].max()
    if last < 0.5 and (last < 0.01 or last < 1.02 * before):
        return "stands"
    trend = ", less and less" if last < 0.98 * before else ", more and more" if last > 1.02 * before else ""
    return f"rocks, +-{last:.2g} deg{trend}"


def run(w_n, zeta, L, T, processor, sensor, wires, theta0, t_end):
    K_p, K_d = gains(w_n, zeta, L)
    w, phi, tau = margin(K_p, K_d, L)
    r = {"K_p": K_p, "K_d": K_d, "w": w, "phi": phi, "tau": tau, "edge": {}, "stages": {}}
    th0 = np.radians(theta0)
    for share in (0.95, 1.05):                         # just below and just above the limit, with no sampling
        d = round(1000 * share * tau) / 1000
        r["edge"][d] = balance(K_p, K_d, L, d, 0, th0, 20.0)
    late = 0.0
    for name, ms in (("model", 0), ("software", 0), ("processor", processor), ("hardware", sensor + wires)):
        late += ms / 1000
        period = 0.0 if name == "model" else T / 1000
        r["stages"][name] = (late + period / 2, balance(K_p, K_d, L, late, period, th0, t_end))
    return r


def report(r, p):
    print(f"gains K_p = {r['K_p']:.1f} 1/s^2, K_d = {r['K_d']:.1f} 1/s; "
          f"crossover {r['w']:.1f} rad/s, phase margin {np.degrees(r['phi']):.1f} deg")
    print(f"the loop survives a delay of {1000 * r['tau']:.1f} ms, as long as the tilt is small")
    for d, z in r["edge"].items():
        print(f"  {1000 * d:3.0f} ms: it {verdict(z)}")
    print(f"stage by stage, with a controller that runs every {p.T:g} ms:")
    for name, (d, z) in r["stages"].items():
        print(f"  {name + ' in the loop':22s} {1000 * d:5.0f} ms: it {verdict(z)}")


def plot(fig, r, p):
    ax = fig.add_subplot()
    for name, (d, z) in r["stages"].items():
        ax.plot(z[:, 0], np.degrees(z[:, 1]), label=f"{name}, {1000 * d:.0f} ms")
    ax.set_xlim(0, min(p.t_end, 5))
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tilt [deg]")
    ax.legend()


def verify(r, p):
    assert abs(1000 * r["tau"] - 70.7) < 0.05 and abs(np.degrees(r["phi"]) - 60.1) < 0.05 and abs(r["w"] - 14.8) < 0.05
    assert [verdict(z)[:5] for z in r["edge"].values()] == ["stand", "rocks"]
    assert [verdict(z)[:5] for _, z in r["stages"].values()] == ["stand", "stand", "stand", "falls"]
    assert [round(1000 * d) for d, _ in r["stages"].values()] == [0, 10, 35, 90]
    # the crossover and the phase once more, from the open loop itself
    L_jw = (r["K_p"] + 1j * r["K_d"] * r["w"]) / (-(r["w"] ** 2) - G / p.L)
    assert abs(abs(L_jw) - 1) < 1e-9 and abs(np.angle(-L_jw) - r["phi"]) < 1e-9
    where = r["stages"]["processor"][1][:, 2]
    assert abs(where[-1] - where[-2000]) < 0.002                     # and it stands still


EXPERIMENT = Experiment(
    "The delay that a balancing robot survives", run, report, plot, verify=verify, figsize=(8.5, 4.4),
    params=[
        Param("w_n", 10.0, 4.0, 30.0, "rad/s", "how fast the controller is meant to be"),
        Param("zeta", 0.7, 0.3, 1.5, "", "its damping"),
        Param("L", 0.5, 0.05, 1.5, "m", "height of the mass above the axle"),
        Param("T", 20.0, 1.0, 60.0, "ms", "the controller runs once in this time"),
        Param("processor", 25.0, 0.0, 100.0, "ms", "the robot's own processor needs this for an answer"),
        Param("sensor", 40.0, 0.0, 100.0, "ms", "delay of the sensor and its filter"),
        Param("wires", 15.0, 0.0, 100.0, "ms", "delay of the messages to the motors"),
        Param("theta0", 3.0, 0.5, 20.0, "deg", "tilt at the start"),
        Param("t_end", 10.0, 2.0, 30.0, "s", "simulated time"),
    ],
    tries=[
        ("--sensor 5", "a sensor without the slow filter: the same robot, with the same code, stands again"),
        ("--sensor 24", "74 ms in all, a little past the limit: it doesn't fall, and it never comes to rest"),
        ("--w_n 20", "a controller twice as fast survives half the delay, 36.5 ms, and falls almost at once"),
        ("--w_n 6 --t_end 20", "a slower one survives 107.7 ms: it stands even with the slow sensor"),
        ("--L 0.1", "a small robot falls faster, and survives less"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
