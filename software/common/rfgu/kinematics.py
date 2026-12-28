"""Kinematics of robot arms, from Season 2: forward kinematics, Jacobians, inverse kinematics.

Conventions as in Lynch and Park (2017): a screw axis S = (omega, v) in the space frame {s}, the home
pose M (all joints at zero), and

    T_sb(q) = e^([S_1] q_1) ... e^([S_n] q_n) M          the product of exponentials (Ep 2.4)
    V_s = J_s(q) q_dot,   V_b = J_b(q) q_dot              the space and body Jacobians (Ep 2.6)

The episodes whose subject is one of these algorithms (fkin in 2.4, jacobian in 2.6, ikin and dls in
2.9) keep their own line-by-line copy; this module is for the episodes that only use them. Arrays of
screw axes hold one axis per column, shape (6, n).
"""

from __future__ import annotations

import numpy as np

from rfgu.lie import adjoint, inv_T, matexp6, matlog6, rot_x, rot_z, transform

# --------------------------------------------------------------------------- Denavit-Hartenberg (Ep 2.3)


def dh_standard(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """One link's transform, standard DH: Rot_z(theta) Trans_z(d) Trans_x(a) Rot_x(alpha)."""
    return transform(rot_z(theta), np.array([0, 0, d])) @ transform(rot_x(alpha), np.array([a, 0, 0]))


def dh_modified(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """One link's transform, modified (Craig) DH: Rot_x(alpha) Trans_x(a) Rot_z(theta) Trans_z(d)."""
    return transform(rot_x(alpha), np.array([a, 0, 0])) @ transform(rot_z(theta), np.array([0, 0, d]))


def dh_frames(table: dict, q, convention: str = "standard") -> list[np.ndarray]:
    """The frames T_00 = I, T_01, ..., T_0n of a DH table {"a", "alpha", "d"} (lists) at joint angles q."""
    link = dh_standard if convention == "standard" else dh_modified
    frames = [np.eye(4)]
    for a, alpha, d, theta in zip(table["a"], table["alpha"], table["d"], q):
        frames.append(frames[-1] @ link(a, alpha, d, theta))
    return frames


def screws_from_dh(table: dict) -> tuple[np.ndarray, np.ndarray]:
    """M and the space screw axes of a revolute arm given by its standard DH table (Ep 2.4).

    At home, joint i turns about z_(i-1) through o_(i-1), so S_i = (z_(i-1), -z_(i-1) x o_(i-1)).
    """
    frames = dh_frames(table, np.zeros(len(table["a"])))
    S = []
    for T in frames[:-1]:
        w, o = T[:3, 2], T[:3, 3]
        S.append(np.concatenate([w, -np.cross(w, o)]))
    return frames[-1], np.array(S).T


# Universal Robots' published DH parameters of the UR5 (metres, radians).
UR5_DH = {"a": [0.0, -0.425, -0.39225, 0.0, 0.0, 0.0],
          "alpha": [np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0],
          "d": [0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823]}


def ur5() -> tuple[np.ndarray, np.ndarray]:
    """The UR5 six-axis arm, the series' running example of Season 2: (M, Slist)."""
    return screws_from_dh(UR5_DH)


# --------------------------------------------------------------------------- forward kinematics (Ep 2.4)


def body_screws(M: np.ndarray, Slist: np.ndarray) -> np.ndarray:
    """The same axes in the end-effector frame at home: B_i = [Ad_(M^-1)] S_i."""
    return adjoint(inv_T(M)) @ Slist


def fkin_space(M: np.ndarray, Slist: np.ndarray, q) -> np.ndarray:
    T = np.eye(4)
    for i in range(Slist.shape[1]):
        T = T @ matexp6(Slist[:, i] * q[i])
    return T @ M


def fkin_body(M: np.ndarray, Blist: np.ndarray, q) -> np.ndarray:
    T = M.copy()
    for i in range(Blist.shape[1]):
        T = T @ matexp6(Blist[:, i] * q[i])
    return T


def joint_frames(M: np.ndarray, Slist: np.ndarray, q) -> list[np.ndarray]:
    """For drawing: the products e^([S_1]q_1)...e^([S_i]q_i), whose motion carries joint i+1's axis."""
    out, T = [np.eye(4)], np.eye(4)
    for i in range(Slist.shape[1]):
        T = T @ matexp6(Slist[:, i] * q[i])
        out.append(T.copy())
    return out


def joint_points(M: np.ndarray, Slist: np.ndarray, q) -> np.ndarray:
    """A point on each joint axis, where it is at q, and the end effector: a stick figure of the arm."""
    pts = []
    for i, T in enumerate(joint_frames(M, Slist, q)[:-1]):
        w, v = Slist[:3, i], Slist[3:, i]
        p_home = np.cross(w, v)                        # the point of the axis closest to the origin
        pts.append((T @ np.append(p_home, 1.0))[:3])
    pts.append(fkin_space(M, Slist, q)[:3, 3])
    return np.array(pts)


# --------------------------------------------------------------------------- Jacobians (Ep 2.6, 2.7)


def jacobian_space(Slist: np.ndarray, q) -> np.ndarray:
    J = Slist.astype(float).copy()
    T = np.eye(4)
    for i in range(1, Slist.shape[1]):
        T = T @ matexp6(Slist[:, i - 1] * q[i - 1])
        J[:, i] = adjoint(T) @ Slist[:, i]
    return J


def jacobian_body(Blist: np.ndarray, q) -> np.ndarray:
    n = Blist.shape[1]
    J = Blist.astype(float).copy()
    T = np.eye(4)
    for i in range(n - 2, -1, -1):
        T = T @ matexp6(-Blist[:, i + 1] * q[i + 1])
        J[:, i] = adjoint(T) @ Blist[:, i]
    return J


def point_jacobian(Slist: np.ndarray, q, p: np.ndarray, upto: int) -> np.ndarray:
    """J_p (3 x n): the velocity of the point p (in {s}, where it is now) carried by the first `upto` joints."""
    Js = jacobian_space(Slist, q)
    Jp = np.zeros((3, Slist.shape[1]))
    for i in range(upto):
        w, v = Js[:3, i], Js[3:, i]
        Jp[:, i] = np.cross(w, p) + v                   # the velocity of p: v + omega x p
    return Jp


# --------------------------------------------------------------------------- inverse kinematics (Ep 2.9)


def dls_step(J: np.ndarray, V: np.ndarray, lam_max: float = 0.05, sigma0: float = 0.05) -> np.ndarray:
    """Damped least squares: a joint step that stays bounded near singularities."""
    a, sigma, bT = np.linalg.svd(J, full_matrices=False)
    s_min = sigma[-1]
    lam2 = 0.0 if s_min >= sigma0 else (1 - (s_min / sigma0) ** 2) * lam_max ** 2
    return sum(sigma[i] / (sigma[i] ** 2 + lam2) * (a[:, i] @ V) * bT[i] for i in range(len(sigma)))


def ikin(M, Slist, T_sd, q0, eps_w=1e-6, eps_v=1e-6, K=100, damped=False, lam_max=0.05, sigma0=0.05):
    """Newton-Raphson inverse kinematics with the body Jacobian; returns (q, converged, iterations)."""
    q = np.array(q0, dtype=float)
    for k in range(K + 1):
        T_sb = fkin_space(M, Slist, q)
        V_b = matlog6(inv_T(T_sb) @ T_sd)
        if np.linalg.norm(V_b[:3]) < eps_w and np.linalg.norm(V_b[3:]) < eps_v:
            return q, True, k
        if k == K:
            break
        J_b = adjoint(inv_T(T_sb)) @ jacobian_space(Slist, q)
        q = q + (dls_step(J_b, V_b, lam_max, sigma0) if damped else np.linalg.pinv(J_b) @ V_b)
    return q, False, K


# --------------------------------------------------------------------------- planar arms (Ep 2.2, 2.5, 2.8)


def fk_planar(L, q) -> np.ndarray:
    """The joints and the hand of a planar arm with links L at angles q (relative): shape (n + 1, 2)."""
    phi = np.cumsum(q)
    steps = np.c_[np.asarray(L) * np.cos(phi), np.asarray(L) * np.sin(phi)]
    return np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])


def jacobian_planar(L, q, upto: int | None = None, s: float = 1.0) -> np.ndarray:
    """2 x n Jacobian of a point on link `upto` (1-based, the hand by default), a fraction s along it."""
    L, q = np.asarray(L, float), np.asarray(q, float)
    n = len(q)
    upto = n if upto is None else upto
    lengths = L.copy()
    lengths[upto:] = 0.0
    lengths[upto - 1] *= s
    phi = np.cumsum(q)
    J = np.zeros((2, n))
    for i in range(upto):
        J[0, i] = -np.sum(lengths[i:] * np.sin(phi[i:]))
        J[1, i] = np.sum(lengths[i:] * np.cos(phi[i:]))
    return J


def ik_2r(L1: float, L2: float, x: float, y: float) -> list[tuple[float, float]]:
    """Every solution (q1, q2) of the 2R arm reaching (x, y): two, one at the edge, or none."""
    c2 = (x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(c2) > 1 + 1e-12:
        return []
    c2 = np.clip(c2, -1.0, 1.0)
    sols = []
    for sign in (1.0, -1.0):
        q2 = sign * np.arccos(c2)
        q1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
        sols.append((float(np.arctan2(np.sin(q1), np.cos(q1))), float(q2)))
        if abs(np.sin(q2)) < 1e-12:
            break
    return sols


# --------------------------------------------------------------------------- time scaling (Ep 2.13)


def quintic(q_start, q_end, T: float, t):
    """Rest-to-rest motion with the quintic time scaling: q(t), q_dot(t), q_ddot(t)."""
    tb = np.clip(np.asarray(t, float) / T, 0.0, 1.0)
    s = 10 * tb**3 - 15 * tb**4 + 6 * tb**5
    sd = (30 * tb**2 - 60 * tb**3 + 30 * tb**4) / T
    sdd = (60 * tb - 180 * tb**2 + 120 * tb**3) / T**2
    dq = np.asarray(q_end, float) - np.asarray(q_start, float)
    q0 = np.asarray(q_start, float)
    return (q0 + np.multiply.outer(s, dq), np.multiply.outer(sd, dq), np.multiply.outer(sdd, dq))
