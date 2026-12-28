"""Robotics from the Ground Up - Episode 0.5, "Your Robotics Toolkit"
Hello, robot: a pendulum simulated twice, in the MuJoCo physics simulator and in ten lines of NumPy.

The pendulum: a ball of mass m and radius r_b on a rod of length L (the rod weighs nothing), on a
hinge with viscous damping b. Its equation of motion, from Newton's laws for a rotating body:

    I theta'' = -m g L sin(theta) - b theta'        I = m L^2 + (2/5) m r_b^2

MuJoCo builds the same equation from a description of the body (the MJCF text in model_xml), and
integrates it; rk4() integrates it in NumPy. If both agree, that is a good sign for the simulator
and for your own code, though not a proof. Without MuJoCo installed, only the NumPy version runs.
Both use the fourth-order Runge-Kutta method unless you pick another integrator for MuJoCo: its
default, semi-implicit Euler, is faster and less accurate.

    python hello_robot.py --engine both        compare the two (the default)
    python hello_robot_viewer.py               watch MuJoCo's pendulum in its own window
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

G = 9.81      # m/s^2
R_BALL = 0.03  # m


def model_xml(L, m, b, dt, integrator="RK4"):
    """The pendulum in MuJoCo's MJCF format: a body with a hinge, a weightless rod and a ball."""
    return f"""
<mujoco model="hello robot">
  <option timestep="{dt}" integrator="{integrator}" gravity="0 0 -{G}"/>
  <worldbody>
    <light pos="0 -1 2"/>
    <geom type="plane" size="1 1 0.01" pos="0 0 -{L + 0.3}" rgba=".9 .9 .9 1"/>
    <body name="pendulum">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="{b}"/>
      <geom type="capsule" fromto="0 0 0 0 0 -{L}" size="0.008" density="0" rgba=".5 .5 .5 1"/>
      <geom type="sphere" pos="0 0 -{L}" size="{R_BALL}" mass="{m}" rgba=".17 .58 .28 1"/>
    </body>
  </worldbody>
</mujoco>"""


def rk4(L, m, b, theta0, dt, t_end):
    """theta(t) by the classic fourth-order Runge-Kutta method."""
    I = m * L ** 2 + 0.4 * m * R_BALL ** 2

    def f(s):
        theta, omega = s
        return np.array([omega, (-m * G * L * np.sin(theta) - b * omega) / I])

    n = int(round(t_end / dt))
    s = np.array([theta0, 0.0])
    out = np.empty((n + 1, 2))
    out[0] = s
    for k in range(n):
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[k + 1] = s
    return out


def mujoco_run(L, m, b, theta0, dt, t_end, integrator):
    import mujoco
    model = mujoco.MjModel.from_xml_string(model_xml(L, m, b, dt, integrator))
    data = mujoco.MjData(model)
    data.qpos[0] = theta0
    n = int(round(t_end / dt))
    out = np.empty((n + 1, 2))
    out[0] = data.qpos[0], data.qvel[0]
    for k in range(n):
        mujoco.mj_step(model, data)
        out[k + 1] = data.qpos[0], data.qvel[0]
    return out


def has_mujoco():
    try:
        import mujoco  # noqa: F401
        return True
    except ImportError:
        return False


def run(L, m, b, theta0, dt, t_end, engine, integrator):
    I = m * L ** 2 + 0.4 * m * R_BALL ** 2
    if b * dt / I > 2.5 and (engine != "mujoco" or integrator == "RK4"):  # beyond 2.8, Runge-Kutta blows up
        raise SystemExit("the damping stops such a light pendulum within one time step: "
                         f"take dt below {2.5 * I / b:.2g} s, or less damping, a longer rod or a heavier ball")
    th0 = np.radians(theta0)
    t = np.arange(int(round(t_end / dt)) + 1) * dt
    res = {"t": t, "I": I, "runs": {}}
    if engine in ("both", "numpy"):
        res["runs"]["numpy"] = rk4(L, m, b, th0, dt, t_end)
    if engine in ("both", "mujoco"):
        if has_mujoco():
            res["runs"]["mujoco"] = mujoco_run(L, m, b, th0, dt, t_end, integrator)
        else:
            res["missing"] = True
            res["runs"].setdefault("numpy", rk4(L, m, b, th0, dt, t_end))
    res["energy"] = {name: 0.5 * res["I"] * s[:, 1] ** 2 + m * G * L * (1 - np.cos(s[:, 0]))
                     for name, s in res["runs"].items()}
    return res


def period(t, theta):
    """Mean time between upward zero crossings of theta."""
    up = np.where((theta[:-1] < 0) & (theta[1:] >= 0))[0]
    if len(up) < 2:
        return None
    crossings = t[up] - theta[up] * (t[up + 1] - t[up]) / (theta[up + 1] - theta[up])
    return float(np.mean(np.diff(crossings)))


def report(res, p):
    if res.get("missing"):
        print('MuJoCo is not installed, so only the NumPy version ran: pip install -e "software[sim]"')
    T_small = 2 * np.pi * np.sqrt(res["I"] / (p.m * G * p.L))
    print(f"pendulum L = {p.L} m, m = {p.m} kg, damping b = {p.b} N m s, released from {p.theta0} deg")
    print(f"small-angle period 2 pi sqrt(I / (m g L)) = {T_small:.4f} s")
    for name, s in res["runs"].items():
        T = period(res["t"], s[:, 0])
        e = res["energy"][name]
        T_text = f"{T:.4f} s" if T else "not measured (fewer than two swings: raise t_end)"
        print(f"  {name:7s} period {T_text}, after {res['t'][-1]:g} s the swing is "
              f"{np.degrees(np.max(np.abs(s[-int(1.0 / p.dt):, 0]))):.2f} deg and "
              f"{100 * (1 - e[-1] / e[0]):.1f} % of the energy is gone")
    if len(res["runs"]) == 2:
        diff = np.max(np.abs(res["runs"]["numpy"][:, 0] - res["runs"]["mujoco"][:, 0]))
        print(f"largest difference between MuJoCo and NumPy: {np.degrees(diff):.2e} deg")


def plot(fig, res, p):
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    styles = {"numpy": dict(color=pl.STATE, lw=2.5, alpha=0.6), "mujoco": dict(color=pl.MEASURED, lw=1, ls="--")}
    for name, s in res["runs"].items():
        ax1.plot(res["t"], np.degrees(s[:, 0]), label=name, **styles[name])
        ax2.plot(res["t"], res["energy"][name], label=name, **styles[name])
    ax1.set_ylabel("angle [deg]")
    ax1.legend()
    ax1.set_title(f"hello, robot: a pendulum released from {p.theta0:g} deg")
    ax2.set_ylabel("energy [J]")
    ax2.set_xlabel("time [s]")


def verify(res, p):
    """MuJoCo and NumPy agree to better than a thousandth of a degree."""
    if len(res["runs"]) == 2:
        assert np.max(np.abs(res["runs"]["numpy"][:, 0] - res["runs"]["mujoco"][:, 0])) < np.radians(1e-3)


EXPERIMENT = Experiment(
    "Hello, robot: MuJoCo and NumPy", run, report, plot, verify=verify,
    params=[
        Param("L", 0.5, 0.1, 2.0, "m", "length"),
        Param("m", 1.0, 0.1, 5.0, "kg", "mass of the ball"),
        Param("b", 0.02, 0.0, 1.0, "N m s", "damping of the hinge"),
        Param("theta0", 30.0, 1.0, 179.0, "deg", "angle it is released from"),
        Param("dt", 0.002, 0.0005, 0.05, "s", "time step"),
        Param("t_end", 5.0, 1.0, 20.0, "s", "simulated time"),
        Param("engine", "both", choices=["both", "mujoco", "numpy"], help="which simulation to run"),
        Param("integrator", "RK4", choices=["RK4", "Euler", "implicitfast"], help="MuJoCo's integrator"),
    ],
    tries=[
        ("--b 0", "no damping: the energy stays constant, a check on both integrators"),
        ("--b 0.5", "heavy damping: the swing dies out in a few seconds"),
        ("--theta0 170", "released near the top: a long, slow first swing"),
        ("--integrator Euler", "MuJoCo's default integrator: at this small step it still agrees to a "
                               "fraction of a degree"),
        ("--integrator Euler --dt 0.02", "a coarse step with Euler: the two simulations drift more than a "
                                         "degree apart"),
        ("--L 2 --t_end 10", "four times the length: twice the period"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
