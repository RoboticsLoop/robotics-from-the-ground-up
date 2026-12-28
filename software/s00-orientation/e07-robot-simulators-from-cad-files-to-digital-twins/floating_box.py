"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
A box slides across the floor, and floats a little while it does.

Coulomb friction couples two things: the force that holds the box up, and the force that brakes it. The exact problem
has no fast and safe solution, so every engine changes it a little. MuJoCo makes it convex: there is always one
answer, and a sliding body may lift off a bit. Here a flat box starts at 2 m/s on a floor with a friction coefficient
of 0.5. The script prints how far its lowest corner rises above its place at rest, and compares the braking distance
with v^2 / (2 mu g).
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

XML = """
<mujoco>
  <option timestep="{dt}" cone="{cone}"/>
  <worldbody>
    <geom type="plane" size="0 0 1" friction="{mu}"/>
    <body pos="0 0 0.02">
      <freejoint/>
      <geom name="box" type="box" size="0.1 0.1 0.02" mass="1" friction="{mu}"/>
    </body>
  </worldbody>
</mujoco>"""
CORNERS = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.02, 0.02)])


def run(speed, mu, dt, cone):
    import mujoco
    m = mujoco.MjModel.from_xml_string(XML.format(dt=dt, mu=mu, cone=cone))
    d = mujoco.MjData(m)
    low = lambda: (d.geom_xpos[1][2] + CORNERS @ d.geom_xmat[1].reshape(3, 3)[2]).min()
    while d.time < 0.5:                       # come to rest
        mujoco.mj_step(m, d)
    rest, t0, x0 = low(), d.time, d.qpos[0]
    d.qvel[0] = speed
    rows = []
    while d.time < t0 + speed / (mu * 9.81) + 0.4:
        mujoco.mj_step(m, d)
        rows.append((d.time - t0, d.qpos[0] - x0, d.qvel[0], low() - rest))
    return {"z": np.array(rows), "rest": rest}


def report(r, p):
    z = r["z"]
    moving = z[:, 2] > 0.02
    print(f"at rest, the box sinks into the floor by {-1000 * r['rest']:.2f} mm")
    print(f"while it slides, its lowest corner rises by up to {max(0.0, 1000 * z[moving, 3].max()):.2f} mm")
    print(f"braking distance {1000 * z[-1, 1]:.0f} mm; "
          f"the formula gives {1000 * p.speed**2 / (2 * p.mu * 9.81):.0f} mm")


def plot(fig, r, p):
    a, b = fig.subplots(2, 1, sharex=True)
    a.plot(r["z"][:, 0], r["z"][:, 2], color=pl.COMMAND)
    a.set_ylabel("speed [m/s]")
    b.plot(r["z"][:, 0], 1000 * r["z"][:, 3], color=pl.STATE)
    b.set_ylabel("lowest corner [mm]")
    b.set_xlabel("time [s]")


def verify(r, p):
    z = r["z"]
    assert abs(z[-1, 3]) < 2e-5, "at the end it lies on the floor again"
    assert abs(z[-1, 1] / (p.speed**2 / (2 * p.mu * 9.81)) - 1) < 0.05, "braking distance"


EXPERIMENT = Experiment(
    "The floating box", run, report, plot, verify=verify, figsize=(7.0, 4.6),
    params=[
        Param("speed", 2.0, 0.1, 5.0, "m/s", "the box's speed at the start"),
        Param("mu", 0.5, 0.05, 1.5, "", "friction coefficient"),
        Param("dt", 0.002, 0.0002, 0.005, "s", "time step"),
        Param("cone", "elliptic", choices=["elliptic", "pyramidal"], help="the friction cone, round or four-sided"),
    ],
    tries=[
        ("--speed 0.5", "a slower box floats less"),
        ("--dt 0.0005", "a quarter of the step: it floats about half as high"),
        ("--cone pyramidal", "MuJoCo's default, a cone with four sides: it floats about as much"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
