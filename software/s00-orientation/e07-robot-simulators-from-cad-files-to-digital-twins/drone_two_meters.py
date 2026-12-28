"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
A drone flies two meters to the right. It has only four propellers, so it has to lean.

Seen from the side, with the thrust T of all four together and the moment M that front and rear make by their
difference:

    m x'' = T sin(q),   m z'' = T cos(q) - m g,   I q'' = M              q: how far it leans to the right

The way is given: 2 m in t_f seconds, smooth at both ends. The controller asks for the lean that goes with the
acceleration, q = atan(x'' / g), and corrects what is missing. The thrust of a propeller grows with the square of its
speed, T = k w^2, so its speed, as a share of the one that hovers, is the root of its share of the thrust.

On Mars, the same drone hovers at a speed w with k w^2 = m g / 4, too, but k is proportional to the density of the air:

    w_Mars / w_Earth = sqrt( (g_Mars / g_Earth) (rho_Earth / rho_Mars) )
"""

import numpy as np

from rfgu import plotting as pl
from rfgu import robots
from rfgu.experiment import Experiment, Param

G = 9.81


def body():
    """From the robot's file: mass, moment of inertia about the pitch axis, and how far ahead of the center of mass the
    propellers are."""
    import mujoco
    m = robots.load("quadrotor", "quadrotor.xml")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    M = m.body_mass.sum()
    c = (m.body_mass[:, None] * d.xipos).sum(0) / M
    J = np.zeros((3, 3))
    for i in range(1, m.nbody):
        R, r = d.ximat[i].reshape(3, 3), d.xipos[i] - c
        J += R @ np.diag(m.body_inertia[i]) @ R.T + m.body_mass[i] * (r @ r * np.eye(3) - np.outer(r, r))
    x = {m.site(i).name: d.site_xpos[i][0] - c[0] for i in range(m.nsite) if m.site(i).name.startswith("rotor")}
    return M, J[1, 1], max(x.values()), min(x.values()), c


def way(t, t_f, far):
    """Position, speed, acceleration, jerk and its change along the smooth way."""
    s = np.clip(t / t_f, 0, 1)
    p = [35 * s**4 - 84 * s**5 + 70 * s**6 - 20 * s**7,
         (140 * s**3 - 420 * s**4 + 420 * s**5 - 140 * s**6) / t_f,
         (420 * s**2 - 1680 * s**3 + 2100 * s**4 - 840 * s**5) / t_f**2,
         (840 * s - 5040 * s**2 + 8400 * s**3 - 4200 * s**4) / t_f**3,
         (840 - 10080 * s + 25200 * s**2 - 16800 * s**3) / t_f**4 * (0 < s < 1)]
    return [far * v for v in p]


def run(far, t_f, t_0, t_end, dt=0.001):
    m, I, a, b, _ = body()                                    # a > 0: the front pair's lever, b < 0: the rear pair's
    x, out = np.zeros(6), []                                  # x, z, q and their speeds
    for k in range(int(round(t_end / dt)) + 1):
        t = k * dt
        p, v, acc, jerk, snap = way(t - t_0, t_f, far)
        want = acc + 6 * (p - x[0]) + 5 * (v - x[3])
        up = G - 6 * x[1] - 5 * x[4]
        q = np.arctan2(want, up)
        w = jerk * G / (G * G + acc * acc)  # how fast the lean of the given way changes, and how that changes
        dw = (snap * G * (G * G + acc**2) - 2 * jerk**2 * G * acc) / (G * G + acc**2) ** 2
        M = I * (dw + 200 * (q - x[2]) + 28 * (w - x[5]))
        T = m * (want * np.sin(x[2]) + up * np.cos(x[2]))
        front, rear = (M + T * b) / (b - a), (M + T * a) / (a - b)  # front + rear = T, a front + b rear = -M: nose down
        out.append((t, *x, front / 2, rear / 2))
        f = lambda s: np.array([s[3], s[4], s[5], T * np.sin(s[2]) / m, T * np.cos(s[2]) / m - G, M / I])
        k1 = f(x)
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + f(x + dt * k3))
    return {"z": np.array(out), "m": m, "I": I, "arms": (a, b), "mars": [mars(r) for r in (0.017, 0.014)]}


def mars(rho, g=3.71, rho_earth=1.225):
    return np.sqrt(g / G * rho_earth / rho)


def report(r, p):
    z, hover = r["z"], r["m"] * G / 4
    q, share = np.degrees(z[:, 3]), np.sqrt(np.maximum(z[:, 7:9], 0) / hover)
    print(f"{r['m']:.2f} kg, I = {r['I']:.5f} kg m^2; each propeller carries {hover:.2f} N while it hovers")
    print(f"it leans up to {q.max():.1f} degrees to the right, then {abs(q.min()):.1f} to the left; "
          f"fastest {z[:, 4].max():.2f} m/s")
    if z[:, 7:9].min() < 0:
        print(f"too fast for this drone: a propeller would have to push down with {-z[:, 7:9].min():.2f} N, "
              "and it can only pull up")
    else:
        print(f"the propellers turn at {100 * share.min():.0f} to {100 * share.max():.0f} % of the speed that hovers")
    print(f"after {z[-1, 0]:g} s it is at x = {z[-1, 1]:.3f} m, z = {round(1000 * z[-1, 2], 1) + 0:.1f} mm")
    print(f"on Mars, the same propellers would have to turn {r['mars'][0]:.1f} to {r['mars'][1]:.1f} times as fast "
          "(air of 0.017 to 0.014 kg/m^3)")


def plot(fig, r, p):
    a1, a2, a3 = fig.subplots(3, 1, sharex=True)
    z = r["z"]
    a1.plot(z[:, 0], z[:, 1], color=pl.STATE)
    a1.set_ylabel("x [m]")
    a2.plot(z[:, 0], np.degrees(z[:, 3]), color=pl.STATE)
    a2.set_ylabel("lean [deg]")
    for k, name in ((7, "front"), (8, "rear")):
        a3.plot(z[:, 0], 100 * np.sqrt(np.maximum(z[:, k], 0) / (r["m"] * G / 4)), label=name)
    a3.set_ylabel("propellers' speed [%]")
    a3.set_xlabel("time [s]")
    a3.legend()


def verify(r, p):
    """MuJoCo gets the same four thrusts, step by step, and flies the same way; and it arrives."""
    import mujoco
    z = r["z"]
    m = robots.load("quadrotor", "quadrotor.xml")
    m.opt.timestep, m.opt.integrator = 0.001, mujoco.mjtIntegrator.mjINT_RK4
    d = mujoco.MjData(m)
    d.qpos[2] += 5.0                                          # far from the floor
    mujoco.mj_forward(m, d)
    c0 = d.subtree_com[0].copy()
    front = ["front" in m.actuator(i).name for i in range(m.nu)]
    worst = 0.0
    for row in z[:-1]:
        d.ctrl[:] = np.where(front, row[7], row[8])
        mujoco.mj_step(m, d)
        mujoco.mj_comPos(m, d)
        c = d.subtree_com[0] - c0
        now = z[min(len(z) - 1, round(d.time / 0.001))]
        worst = max(worst, abs(c[0] - now[1]), abs(c[2] - now[2]))
    assert worst < 0.02, worst
    assert abs(z[-1, 1] - p.far) < 0.005 and abs(z[-1, 3]) < 0.01
    assert z[:, 7:9].min() > 0 and z[:, 7:9].max() < 8        # what the motors can do


EXPERIMENT = Experiment(
    "A drone flies two meters to the right", run, report, plot, verify=verify, figsize=(7.0, 5.6),
    params=[
        Param("far", 2.0, 0.2, 6.0, "m", "how far"),
        Param("t_f", 2.0, 1.0, 5.0, "s", "how long it takes"),
        Param("t_0", 0.5, 0.0, 2.0, "s", "when it starts"),
        Param("t_end", 3.5, 2.0, 9.0, "s", "simulated time"),
    ],
    tries=[("--t_f 1.5", "in a hurry: it leans much more"), ("--t_f 4 --t_end 5", "with time: you hardly see it lean")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
