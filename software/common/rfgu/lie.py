"""Rotations and rigid-body motions: SO(2), SO(3), SE(3), quaternions, twists and wrenches.

The functions Season 1 teaches, for the episodes after it. Each one names the episode that explains it,
and the Algorithm Library's functions (matexp3, matlog3, slerp, matexp6, matlog6) follow its pseudocode
line by line, with the same names.

Conventions (Lynch and Park, Modern Robotics, 2017): a twist is V = (omega, v) and a wrench F = (m, f),
angular part first; T_ab is the pose of frame {b} in frame {a}; quaternions are q = (w, x, y, z), the
scalar first.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


# ----------------------------------------------------------------------------- angles (Ep 1.4, 1.8)
def wrap(angle):
    """An angle, or the difference of two, wrapped to (-pi, pi]: the short way round the circle (Ep 1.4)."""
    a = np.mod(np.asarray(angle, dtype=float) + np.pi, 2 * np.pi) - np.pi
    return np.where(a == -np.pi, np.pi, a) if np.ndim(a) else (np.pi if a == -np.pi else float(a))


def rot2(theta):
    """The 2D rotation matrix (Ep 1.8)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


# ----------------------------------------------------------------------------- SO(3) (Ep 1.9 to 1.11)
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def skew(w):
    """[w]: the skew-symmetric matrix with [w] x = w x x (Ep 1.11)."""
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def unskew(W):
    """The vector w of a skew-symmetric matrix [w] (the 'vee' operator)."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


def matexp3(omega_theta):
    """Algorithm matexp3, Rodrigues' formula: exponential coordinates -> R = e^{[w] theta} (Ep 1.11).

    One change from the pseudocode: below epsilon it returns I + [w theta], the first-order rotation, rather
    than I, so that iterations taking tiny steps (Ep 1.18) still move.
    """
    omega_theta = np.asarray(omega_theta, dtype=float)
    theta = np.linalg.norm(omega_theta)
    if theta < EPS:
        return np.eye(3) + skew(omega_theta)                 # a tiny rotation, to first order
    omega = omega_theta / theta                              # unit axis
    W = skew(omega)
    R = np.eye(3) + np.sin(theta) * W + (1 - np.cos(theta)) * W @ W
    return R


def matlog3(R):
    """Algorithm matlog3: R -> [w] theta, with theta in [0, pi] (Ep 1.11).

    One change from the pseudocode: near R = I it returns (R - R^T) / 2, which is [w] theta to first order
    and exactly 0 at R = I, instead of 0. Small rotations then keep their size (Ep 1.11 shows why).
    """
    c = np.clip(0.5 * (np.trace(R) - 1), -1.0, 1.0)          # c = cos(theta)
    if c > 1 - EPS:                                          # R ~ I: theta below about 4.5e-5 rad
        return 0.5 * (R - R.T)                               # [w] theta to first order
    elif c < -1 + EPS:                                       # theta = pi: R - R^T vanishes
        j = int(np.argmax(np.diag(R)))                       # the best-conditioned column
        omega = (R[:, j] + np.eye(3)[:, j]) / np.sqrt(2 * (1 + R[j, j]))
        return skew(omega) * np.pi
    else:
        theta = np.arccos(c)
        return theta / (2 * np.sin(theta)) * (R - R.T)       # [w] = (R - R^T) / (2 sin theta)


def log3(R):
    """The rotation vector w theta of R (the vector of matlog3)."""
    return unskew(matlog3(R))


def project_so3(M):
    """The rotation matrix closest to M (in the Frobenius norm), by the SVD."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def euler_zyx_to_rot(yaw, pitch, roll):
    """R = Rz(yaw) Ry(pitch) Rx(roll) (Ep 1.10)."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def rot_to_euler_zyx(R):
    """(yaw, pitch, roll) of R = Rz(yaw) Ry(pitch) Rx(roll); at pitch = +-90 deg only yaw -+ roll is defined."""
    pitch = np.arcsin(np.clip(-R[2, 0], -1, 1))
    if abs(np.cos(pitch)) < 1e-9:                            # gimbal lock: set roll = 0
        return np.arctan2(-R[0, 1], R[1, 1]), pitch, 0.0
    return np.arctan2(R[1, 0], R[0, 0]), pitch, np.arctan2(R[2, 1], R[2, 2])


# ----------------------------------------------------------------------------- quaternions (Ep 1.12)
def quat_mul(p, q):
    """The quaternion product p q, with q = (w, x, y, z)."""
    pw, pv = p[0], np.asarray(p[1:])
    qw, qv = q[0], np.asarray(q[1:])
    return np.concatenate([[pw * qw - pv @ qv], pw * qv + qw * pv + np.cross(pv, qv)])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_from_axis_angle(axis, theta):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.concatenate([[np.cos(theta / 2)], np.sin(theta / 2) * axis])


def quat_to_rot(q):
    """The rotation matrix of a unit quaternion."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(R):
    """A unit quaternion of R, with w >= 0 (q and -q are the same rotation)."""
    w = log3(R)
    theta = np.linalg.norm(w)
    q = np.array([1.0, 0, 0, 0]) if theta < EPS else quat_from_axis_angle(w, theta)
    return q if q[0] >= 0 else -q


def slerp(q0, q1, s, eps=1e-6):
    """Algorithm slerp: the unit quaternion at fraction s on the shorter arc from q0 to q1 (Ep 1.12)."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    d = q0 @ q1                                              # dot product in R^4
    if d < 0:                                                # q1 and -q1 are the same rotation
        q1 = -q1
        d = -d
    if d > 1 - eps:                                          # almost equal: interpolate linearly
        q = (1 - s) * q0 + s * q1
        return q / np.linalg.norm(q)
    Omega = np.arccos(d)                                     # angle between q0 and q1 in R^4
    return (np.sin((1 - s) * Omega) * q0 + np.sin(s * Omega) * q1) / np.sin(Omega)


# ----------------------------------------------------------------------------- SE(3) (Ep 1.13, 1.15, 1.16)
def transform(R=None, p=None):
    """The 4x4 homogeneous transform [[R, p], [0, 1]]."""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def inv_T(T):
    """T^-1 = [[R^T, -R^T p], [0, 1]], without a general matrix inverse (Ep 1.13)."""
    R, p = T[:3, :3], T[:3, 3]
    return transform(R.T, -R.T @ p)


def twist_to_matrix(V):
    """[V] in se(3) for V = (omega, v)."""
    M = np.zeros((4, 4))
    M[:3, :3] = skew(V[:3])
    M[:3, 3] = V[3:]
    return M


def matrix_to_twist(M):
    return np.concatenate([unskew(M[:3, :3]), M[:3, 3]])


def adjoint(T):
    """[Ad_T] = [[R, 0], [[p] R, R]]: carries a twist from the frame of T's body to T's reference (Ep 1.15)."""
    R, p = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    Ad[3:, :3] = skew(p) @ R
    return Ad


def matexp6(S_theta):
    """Algorithm matexp6: exponential coordinates (w theta, v theta) -> T = e^{[S] theta} (Ep 1.16)."""
    S_theta = np.asarray(S_theta, dtype=float)
    omega_theta, v_theta = S_theta[:3], S_theta[3:]
    theta = np.linalg.norm(omega_theta)
    if theta < EPS:                                          # (almost) pure translation, with ||v|| = 1
        return transform(np.eye(3) + skew(omega_theta), v_theta)
    omega, v = omega_theta / theta, v_theta / theta          # now ||omega|| = 1
    R = matexp3(omega * theta)
    W = skew(omega)
    G = np.eye(3) * theta + (1 - np.cos(theta)) * W + (theta - np.sin(theta)) * W @ W
    return transform(R, G @ v)


def matlog6(T):
    """Algorithm matlog6: T -> exponential coordinates (w theta, v theta) (Ep 1.16)."""
    R, p = T[:3, :3], T[:3, 3]
    if np.allclose(R, np.eye(3), rtol=0, atol=1e-12):        # pure translation
        return np.concatenate([np.zeros(3), p])              # theta = ||p|| and v = p / theta
    omega_theta = log3(R)                                    # with ||omega|| = 1
    theta = np.linalg.norm(omega_theta)
    omega = omega_theta / theta
    W = skew(omega)
    G_inv = np.eye(3) / theta - 0.5 * W + (1 / theta - 0.5 / np.tan(theta / 2)) * W @ W
    v = G_inv @ p
    return np.concatenate([omega * theta, v * theta])
