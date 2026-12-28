"""Robotics from the Ground Up - Episode 0.5, "Your Robotics Toolkit"
Watch the hello-robot pendulum in MuJoCo's own window.

    python hello_robot_viewer.py                 released from 30 degrees
    python hello_robot_viewer.py --theta0 170    released near the top
    python hello_robot_viewer.py --L 2           four times as long: half as fast

Double-click the ball to select it, then hold Ctrl and drag with the right mouse button to push it.
Space pauses the simulation, and Backspace resets it.

The robot is the pendulum of the series, from its MJCF file (rfgu/robots/pendulum), with the length, the mass and the damping
that you give it. It moves exactly like the model in hello_robot.py.
"""

import argparse
import xml.etree.ElementTree as ET

import numpy as np

from rfgu import robots


def scene_xml(L=0.5, m=1.0, b=0.02):
    """The pendulum on its floor, with a rod of L [m], a ball of m [kg] and a hinge with the damping b [N m s]."""
    folder = robots.path("pendulum").parent
    root = ET.parse(folder / "scene.xml").getroot()              # the floor and the light
    root.remove(root.find("include"))
    root.extend(ET.parse(folder / "pendulum.xml").getroot())     # the robot
    first = lambda tag, key, value: next(e for e in root.iter(tag) if e.get(key) == value)
    root.find("compiler").set("meshdir", str(folder / "meshes"))
    root.find("compiler").set("texturedir", str(folder / "textures"))
    root.find("option").set("integrator", "RK4")                 # as in hello_robot.py

    # what moves: the rod has no mass, and the ball has the inertia of a solid sphere of 3 cm radius
    body = first("body", "name", "pendulum")
    body.find("joint").set("damping", str(b))
    I = 0.4 * m * 0.03 ** 2
    body.find("inertial").attrib.update(pos=f"0 0 {-L}", mass=str(m), fullinertia=f"{I} {I} {I} 0 0 0")

    # what you see: a longer or shorter rod, the ball at its end, and a stand that is high enough
    up = max(0.0, L - 0.55)
    k = 1 + up / 0.62                                            # the post begins 25 mm above the floor and is 0.62 m long
    body.set("pos", f"0 0.04 {0.66 + up}")
    first("mesh", "file", "pendulum_carbon.obj").set("scale", f"1 1 {L / 0.5}")
    first("geom", "mesh", "pendulum_steel").set("pos", f"0 0 {0.5 - L}")
    first("mesh", "file", "stand_aluminium.obj").set("scale", f"1 1 {k}")
    first("geom", "mesh", "stand_aluminium").set("pos", f"0 0 {0.025 * (1 - k)}")
    for part in ("stand_graphite", "stand_actuator", "stand_steel"):   # the head, the motor, the hub
        first("geom", "mesh", part).set("pos", f"0 0 {up}")
    root.find("statistic").attrib.update(center=f"0 0 {0.353 + up / 2}", extent=str(0.776 + up))
    for parent in root.iter("body"):                             # nothing touches anything here
        for shape in [g for g in parent.findall("geom") if g.get("class") == "collision"]:
            parent.remove(shape)
    return ET.tostring(root, encoding="unicode")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=float, default=0.5, help="length [m]")
    ap.add_argument("--m", type=float, default=1.0, help="mass of the ball [kg]")
    ap.add_argument("--b", type=float, default=0.02, help="damping of the hinge [N m s]")
    ap.add_argument("--theta0", type=float, default=30.0, help="angle it is released from [deg]")
    a = ap.parse_args()
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print('this needs MuJoCo: pip install -e "software[sim]"')
        return
    model = mujoco.MjModel.from_xml_string(scene_xml(a.L, a.m, a.b))
    data = mujoco.MjData(model)
    data.qpos[0] = np.radians(a.theta0)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
