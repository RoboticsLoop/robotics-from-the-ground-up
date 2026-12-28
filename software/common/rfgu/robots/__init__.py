"""rfgu.robots - the robots of the series, each as a URDF and as an MJCF file, with their meshes and textures.

    from rfgu import robots
    robots.NAMES                                 # arm2r, arm6, cartpole, pendulum, quadrotor, rover, vacuum
    model = robots.load("arm6")                  # MuJoCo's model of the arm on a floor
    model = robots.load("arm6", "arm6.urdf")     # the same arm from its URDF, without the floor
    robots.path("arm6", "arm6.urdf")             # where a file is, for other programs

Lengths are in meters, angles in radians, masses in kilograms. README.md, in this folder, says what the files hold.
"""
from __future__ import annotations

from pathlib import Path

FOLDER = Path(__file__).resolve().parent
NAMES = tuple(sorted(p.name for p in FOLDER.iterdir() if (p / f"{p.name}.urdf").exists()))


def path(name: str, file: str = "scene.xml") -> Path:
    """A robot's file: scene.xml (the robot on a floor), <name>.xml (MJCF) or <name>.urdf."""
    if name not in NAMES:
        raise ValueError(f"no robot {name!r}: there are {', '.join(NAMES)}")
    return FOLDER / name / file


def load(name: str, file: str = "scene.xml"):
    """MuJoCo's model of a robot."""
    import mujoco
    return mujoco.MjModel.from_xml_path(str(path(name, file)))
