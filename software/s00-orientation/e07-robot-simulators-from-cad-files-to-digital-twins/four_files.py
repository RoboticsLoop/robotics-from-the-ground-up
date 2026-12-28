"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
The same elbow in four languages: files/forearm.urdf, .sdf, .xml (MJCF) and .usda (OpenUSD, as text).

This finds the same two facts in each of them, the mass of the forearm and the limit of its joint, and turns both into
kg and rad. URDF and SDF write the limit in radians, OpenUSD in degrees, and MJCF in degrees unless its compiler line
says angle="radian". With MuJoCo installed, it also loads two of the files, and shows what a slip of the pen does in
each:

    --slip units     "2.8" left in the MJCF file, where 160.43 belongs
    --slip typo      one letter missing in the word "damping" of the URDF and of the MJCF file
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

FILES = Path(__file__).resolve().parent / "files"


def read_urdf(text):
    root = ET.fromstring(text)
    mass, limit = root.find("link[@name='forearm']/inertial/mass"), root.find("joint/limit")
    return float(mass.get("value")), float(limit.get("upper"))


def read_sdf(text):
    model = ET.fromstring(text).find("model")
    mass = model.find("link[@name='forearm']/inertial/mass").text
    return float(mass), float(model.find("joint[@name='joint_3']/axis/limit/upper").text)


def read_mjcf(text):
    root = ET.fromstring(text)
    compiler = root.find("compiler")
    unit = 1.0 if compiler is not None and compiler.get("angle") == "radian" else np.pi / 180
    return float(root.find(".//inertial").get("mass")), float(root.find(".//joint").get("range").split()[1]) * unit


def read_usda(text):
    kg = float(re.search(r"kilogramsPerUnit = (\S+)", text)[1])
    mass, limit = (float(re.search(rf"physics:{name} = (\S+)", text)[1]) for name in ("mass", "upperLimit"))
    return mass * kg, np.radians(limit)


READERS = {"urdf": read_urdf, "sdf": read_sdf, "xml": read_mjcf, "usda": read_usda}


def load(text):
    """What MuJoCo makes of a file: the joint's limit [rad] and its damping, or its complaint."""
    import mujoco
    try:
        m = mujoco.MjModel.from_xml_string(text)
        return f"limit {m.jnt_range[0][1]:.4f} rad, damping {m.dof_damping[0]:g}"
    except ValueError as error:
        return "refused: " + str(error).split("\n")[0]


def run(slip):
    text = {kind: (FILES / f"forearm.{kind}").read_text() for kind in READERS}
    if slip == "units":
        text["xml"] = text["xml"].replace("-160.43 160.43", "-2.8 2.8")
    if slip == "typo":
        text = {k: t.replace("damping=", "dampng=") for k, t in text.items()}
    r = {"facts": {kind: read(text[kind]) for kind, read in READERS.items()}}
    try:
        r["mujoco"] = {kind: load(text[kind]) for kind in ("urdf", "xml")}
    except ImportError:
        r["mujoco"] = {}
    return r


def report(r, p):
    for kind, (m, limit) in r["facts"].items():
        print(f"forearm.{kind:5s} mass {m:.3f} kg, joint limit {limit:.4f} rad = {np.degrees(limit):6.2f} deg")
    for kind, words in r["mujoco"].items():
        print(f"MuJoCo on forearm.{kind}: {words}")


def plot(fig, r, p):
    ax = fig.add_subplot()
    ax.bar(list(r["facts"]), [np.degrees(v[1]) for v in r["facts"].values()], color=pl.COMMAND)
    ax.set_ylabel("how far the joint may turn [deg]")


def verify(r, p):
    for kind, (m, limit) in r["facts"].items():
        assert m == 2.3 and abs(limit - 2.8) < 1e-4, kind


EXPERIMENT = Experiment(
    "One elbow, four languages", run, report, plot, verify=verify, figsize=(7.0, 4.0),
    params=[Param("slip", "none", choices=["none", "units", "typo"], help="a mistake to make in the files")],
    tries=[
        ("--slip units",
         "radians where the file means degrees: the joint may turn by 2.8 degrees, and nothing complains"),
        ("--slip typo", "one missing letter: the MJCF file is refused, and the URDF loses its damping without a word"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
