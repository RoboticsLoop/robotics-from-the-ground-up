"""A simulated arm drives to a target: how far from it does the tool stop?"""

import sys

import mujoco
import numpy as np

from ik import ik
from model import XML, arm

target = np.array([0.35, 0.25])                       # m
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
goal = ik(arm, target)                                # joint angles, rad
tick = 1 / arm["rate"]                                # s
most = arm["speed"] * tick                            # rad in one tick

while data.time < 5.0:
    data.ctrl += np.clip(goal - data.ctrl, -most, most)
    mujoco.mj_step(model, data, nstep=round(tick / model.opt.timestep))

tool = data.site("tool").xpos[:2]
miss = 1000 * np.linalg.norm(tool - target)           # mm
print("PASS" if miss < 5 else "FAIL", f"the tool stops {miss:.1f} mm from the target")
sys.exit(0 if miss < 5 else 1)
