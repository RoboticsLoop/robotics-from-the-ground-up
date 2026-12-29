"""Inverse kinematics: the joint angles that bring the tool to a target."""

import numpy as np


def ik(arm, target):
    """In one step: the law of cosines gives the elbow, then the shoulder."""
    L1, L2 = arm["link_1"], arm["link_2"]
    x, y = target
    q2 = np.arccos((x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2))
    q1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return np.array([q1, q2])
