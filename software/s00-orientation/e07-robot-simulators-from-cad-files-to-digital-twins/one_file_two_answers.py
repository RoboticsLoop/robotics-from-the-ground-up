"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
One URDF, two simulators, two answers: which inertia did each of them use?

A uniform rod hangs from a hinge. Its period grows with sqrt(I / (m g l)), where I is its inertia about the hinge and
l the distance from the hinge to its center of mass:

    a rod about its end      I = m L^2 / 3    (in the file: m L^2 / 12 about the center, plus m (L/2)^2)
    a point at the center    I = m L^2 / 4    so its period is sqrt(3/4) = 0.866 times that of the rod

MuJoCo takes the inertia from the file. PyBullet computes it again from the collision shape unless told not to
(flags=pybullet.URDF_USE_INERTIA_FROM_FILE), and this rod has no collision shape, so only a point mass is left.
Without PyBullet, its answer is calculated here from that rule; with it installed, --engine pybullet runs it as well.
"""

import tempfile
from pathlib import Path

import numpy as np
from scipy.special import ellipk

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

G = 9.81  # m/s^2


def urdf(L, m):
    I = m * L**2 / 12
    return f"""<robot name="rod">
  <link name="base"/>
  <link name="rod">
    <inertial>
      <origin xyz="0 0 {-L / 2}"/>
      <mass value="{m}"/>
      <inertia ixx="{I:.6f}" iyy="{I:.6f}" izz="0.0001" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <joint name="hinge" type="continuous">
    <parent link="base"/><child link="rod"/>
    <axis xyz="0 1 0"/>
  </joint>
</robot>
"""


def exact_period(theta0, L, m, I):
    """The period of a pendulum let go at theta0: 4 sqrt(I / (m g l)) K(sin(theta0 / 2)), K the elliptic integral."""
    return 4 * np.sqrt(I / (m * G * L / 2)) * ellipk(np.sin(theta0 / 2) ** 2)


def swing(theta0, L, m, I, dt, t_end):
    """theta(t) of a pendulum with inertia I about its hinge (Runge-Kutta)."""
    c, n = m * G * L / 2 / I, int(round(t_end / dt))
    q, w, out = theta0, 0.0, np.empty(n + 1)
    out[0] = q
    for k in range(n):
        k1 = w, -c * np.sin(q)
        k2 = w + dt / 2 * k1[1], -c * np.sin(q + dt / 2 * k1[0])
        k3 = w + dt / 2 * k2[1], -c * np.sin(q + dt / 2 * k2[0])
        k4 = w + dt * k3[1], -c * np.sin(q + dt * k3[0])
        q += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        w += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        out[k + 1] = q
    return out


def in_mujoco(theta0, L, m, dt, t_end):
    import mujoco
    model = mujoco.MjModel.from_xml_string(urdf(L, m))
    model.opt.timestep, model.opt.integrator, model.opt.gravity[:] = dt, mujoco.mjtIntegrator.mjINT_RK4, (0, 0, -G)
    data = mujoco.MjData(model)
    data.qpos[0] = theta0
    q = [theta0]
    for _ in range(int(round(t_end / dt))):
        mujoco.mj_step(model, data)
        q.append(data.qpos[0])
    return np.array(q), float(model.body_inertia[1].max())


def in_pybullet(theta0, L, m, dt, t_end, flags=0):
    import pybullet as pb
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "rod.urdf"
        file.write_text(urdf(L, m))
        pb.connect(pb.DIRECT)
        pb.setGravity(0, 0, -G)
        pb.setTimeStep(dt)
        body = pb.loadURDF(str(file), useFixedBase=True, flags=flags)
    pb.setJointMotorControl2(body, 0, pb.VELOCITY_CONTROL, force=0)  # its joints hold still unless told otherwise
    for link in (-1, 0):
        pb.changeDynamics(body, link, linearDamping=0, angularDamping=0, jointDamping=0)
    pb.resetJointState(body, 0, theta0)
    q = [theta0]
    for _ in range(int(round(t_end / dt))):
        pb.stepSimulation()
        q.append(pb.getJointState(body, 0)[0])
    pb.disconnect()
    return np.array(q)


def stopwatch(q, dt):
    """The mean time between two passes of the lowest point in the same direction, between the samples."""
    k = np.where((q[:-1] < 0) & (q[1:] >= 0))[0]
    t = (k - q[k] / (q[k + 1] - q[k])) * dt
    return float(np.diff(t).mean()) if len(t) > 1 else float("nan")


def run(theta0, L, m, dt, t_end, engine):
    I_rod, I_point = m * L**2 / 3, m * L**2 / 4
    q, I_file = in_mujoco(theta0, L, m, dt, t_end)
    r = {"t": np.arange(len(q)) * dt, "mujoco": q, "point": swing(theta0, L, m, I_point, dt, t_end), "I_file": I_file,
         "T_rod": exact_period(theta0, L, m, I_rod), "T_point": exact_period(theta0, L, m, I_point)}
    if engine == "pybullet":
        try:
            r["pybullet"] = in_pybullet(theta0, L, m, dt, t_end)
            r["pybullet, told"] = in_pybullet(theta0, L, m, dt, t_end, flags=2)
        except ImportError:
            raise SystemExit("PyBullet is not installed: pip install pybullet (Windows and Macs have to compile it)")
    return r


def report(r, p):
    print(f"one URDF: a rod of {p.L:g} m and {p.m:g} kg, let go at {p.theta0:g} rad")
    if np.isnan(stopwatch(r["mujoco"], p.dt)):
        print(f"the simulated time is too short to measure a period: it would be {r['T_rod']:.4f} s; try --t_end 20")
        return
    rod, point = stopwatch(r["mujoco"], p.dt), stopwatch(r["point"], p.dt)
    print(f"  MuJoCo                       period {rod:.4f} s   (exact for a rod: {r['T_rod']:.4f} s)")
    print(f"  the rod as a point mass      period {point:.4f} s   (exact for a point: {r['T_point']:.4f} s)")
    for name in ("pybullet", "pybullet, told"):
        if name in r:
            print(f"  {name:28s} period {stopwatch(r[name], p.dt):.4f} s")
    print(f"  their ratio is {point / rod:.4f}, and sqrt(3/4) = {np.sqrt(0.75):.4f}")


def plot(fig, r, p):
    ax = fig.add_subplot()
    ax.plot(r["t"], r["mujoco"], color=pl.STATE, label="MuJoCo: the inertia in the file")
    ax.plot(r["t"], r["point"], color=pl.TARGET, label="a point mass: the rule of PyBullet's default")
    if "pybullet" in r:
        ax.plot(r["t"], r["pybullet"], color=pl.COMMAND, ls="--", label="PyBullet")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("angle [rad]")
    ax.legend(loc="upper right", fontsize=8)


def verify(r, p):
    assert abs(stopwatch(r["mujoco"], p.dt) - r["T_rod"]) < 2e-4
    assert abs(stopwatch(r["point"], p.dt) - r["T_point"]) < 2e-4
    assert abs(r["T_point"] / r["T_rod"] - np.sqrt(0.75)) < 1e-12 and abs(r["I_file"] - p.m * p.L**2 / 12) < 1e-6
    assert f"{r['T_rod']:.4f} {r['T_point']:.4f}" == "1.2350 1.0696"


EXPERIMENT = Experiment(
    "One file, two answers", run, report, plot, verify=verify, figsize=(9.0, 4.2), needs=("mujoco",),
    params=[
        Param("theta0", 1.0, 0.05, 3.0, "rad", "angle it is let go from"),
        Param("L", 0.5, 0.1, 2.0, "m", "length of the rod"),
        Param("m", 1.0, 0.1, 10.0, "kg", "its mass"),
        Param("dt", 0.001, 0.0005, 0.01, "s", "physics step"),
        Param("t_end", 10.0, 3.0, 30.0, "s", "simulated time"),
        Param("engine", "mujoco", choices=["mujoco", "pybullet"], help="pybullet: run PyBullet as well"),
    ],
    tries=[
        ("--m 5", "five times the mass: no difference, so a wrong mass would not have shown"),
        ("--L 2", "four times the length: twice both periods, and the ratio stays"),
        ("--theta0 0.05", "a small swing: 1.1584 s and 1.0032 s, the ratio stays"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
