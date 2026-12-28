"""Dynamics of rigid bodies and robot arms, from Season 3.

Conventions as in Lynch and Park (2017): twists V = (omega, v) and wrenches F = (m, f), each in a
body's own frame; the spatial inertia G = [[I_c, 0], [0, m 1]] in a frame at the center of mass;
gravity g as a vector in the space frame {s}.

    integrators     rk4 and sym_euler (Ep 3.2), leapfrog (Ep 3.6)
    rigid bodies    ad, spatial_inertia, cylinder_inertia, box_inertia (Ep 3.3, 3.4)
    chains          Chain, rnea (Ep 3.8), mass_matrix and forward_dynamics (Ep 3.9), energy
    models          Arm2R, the planar two-link arm in closed form (Ep 3.7), and ur5_like()
    MuJoCo          mjcf(chain): the same chain as an MJCF model, to check our equations against

The episodes whose subject is one of these algorithms (rk4 and sym_euler in 3.2, leapfrog in 3.6,
rnea in 3.8, fwddyn in 3.9) keep their own line-by-line copy; this module is for the episodes that
only use them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from rfgu.kinematics import UR5_DH, dh_frames, ur5
from rfgu.lie import adjoint, inv_T, matexp6, skew

GRAVITY = np.array([0.0, 0.0, -9.81])

# ----------------------------------------------------------------------------------- integrators


def rk4(f, x, u, t, dt):
    """One step of fourth-order Runge-Kutta for x_dot = f(x, u, t) (Ep 3.2)."""
    d1 = f(x, u, t)
    d2 = f(x + dt / 2 * d1, u, t + dt / 2)
    d3 = f(x + dt / 2 * d2, u, t + dt / 2)
    d4 = f(x + dt * d3, u, t + dt)
    return x + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)


def sym_euler(a, q, qd, u, dt):
    """One step of semi-implicit (symplectic) Euler for q_ddot = a(q, q_dot, u): velocity first (Ep 3.2)."""
    qd_new = qd + dt * a(q, qd, u)
    return q + dt * qd_new, qd_new


def leapfrog(grad_V, M_inv, q, p, h):
    """One leapfrog (Stormer-Verlet) step for H = p^T M^-1 p / 2 + V(q): kick, drift, kick (Ep 3.6)."""
    p_half = p - h / 2 * grad_V(q)
    q_new = q + h * (M_inv @ p_half)
    return q_new, p_half - h / 2 * grad_V(q_new)


# ---------------------------------------------------------------------------------- rigid bodies


def ad(V):
    """[ad_V] = [[[omega], 0], [[v], [omega]]]: the Lie bracket of twists (Ep 1.15, 3.4)."""
    out = np.zeros((6, 6))
    out[:3, :3] = skew(V[:3])
    out[3:, 3:] = skew(V[:3])
    out[3:, :3] = skew(V[3:])
    return out


def spatial_inertia(m, I_c):
    """G = [[I_c, 0], [0, m 1]], in a frame at the center of mass."""
    G = np.zeros((6, 6))
    G[:3, :3] = I_c
    G[3:, 3:] = m * np.eye(3)
    return G


def cylinder_inertia(m, r, h, axis=(0.0, 0.0, 1.0)):
    """A uniform cylinder's inertia about its center, its axis along `axis`."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    I_axis, I_perp = m * r * r / 2, m * (3 * r * r + h * h) / 12
    return I_perp * np.eye(3) + (I_axis - I_perp) * np.outer(a, a)


def box_inertia(m, a, b, c):
    """A uniform box of sides a, b, c along x, y, z, about its center."""
    return m / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


# ------------------------------------------------------------------------------------------ chains


@dataclass
class Chain:
    """A serial chain of revolute joints. M_links[i]: the home pose of link i's center-of-mass frame in
    {s}; G[i]: its spatial inertia in that frame; S: the screw axes in {s}, one per column; M_tip: the
    home pose of the tip frame."""
    M_links: list
    G: list
    S: np.ndarray
    M_tip: np.ndarray
    names: list = field(default_factory=list)

    @property
    def n(self):
        return self.S.shape[1]

    @cached_property
    def A(self):
        """Each joint's screw axis in its own link's frame: A_i = [Ad_{M_i^-1}] S_i."""
        return np.column_stack([adjoint(inv_T(self.M_links[i])) @ self.S[:, i] for i in range(self.n)])

    @cached_property
    def rel(self):
        """M_{i,i-1} = M_i^-1 M_{i-1} (M_0 = 1), then M_{n+1,n} for the tip."""
        prev = [np.eye(4)] + list(self.M_links)
        out = [inv_T(self.M_links[i]) @ prev[i] for i in range(self.n)]
        return out + [inv_T(self.M_tip) @ self.M_links[-1]]

    def masses(self):
        return np.array([G[3, 3] for G in self.G])


def rnea(chain: Chain, q, qd, qdd, g=GRAVITY, F_tip=None):
    """Recursive Newton-Euler inverse dynamics: tau = M q_ddot + c(q, q_dot) + g(q) + J^T F_tip (Ep 3.8)."""
    n, A, rel = chain.n, chain.A, chain.rel
    V, Vd = np.zeros(6), np.concatenate([np.zeros(3), -np.asarray(g, float)])
    Vs, Vds, Ts = [], [], []
    for i in range(n):
        T = matexp6(-A[:, i] * q[i]) @ rel[i]                # T_{i,i-1}
        AdT = adjoint(T)
        V = AdT @ V + A[:, i] * qd[i]
        Vd = AdT @ Vd + ad(V) @ A[:, i] * qd[i] + A[:, i] * qdd[i]
        Vs.append(V)
        Vds.append(Vd)
        Ts.append(T)
    F = np.zeros(6) if F_tip is None else np.asarray(F_tip, float)
    T_next = rel[n]
    tau = np.zeros(n)
    for i in range(n - 1, -1, -1):
        F = adjoint(T_next).T @ F + chain.G[i] @ Vds[i] - ad(Vs[i]).T @ chain.G[i] @ Vs[i]
        tau[i] = F @ A[:, i]
        T_next = Ts[i]
    return tau


def mass_matrix(chain: Chain, q):
    """M(q), one column per call of rnea with q_dot = 0, q_ddot = e_i and no gravity (Ep 3.9)."""
    n = chain.n
    return np.column_stack([rnea(chain, q, np.zeros(n), np.eye(n)[i], g=np.zeros(3)) for i in range(n)])


def forward_dynamics(chain: Chain, q, qd, tau, g=GRAVITY, F_tip=None):
    """q_ddot from M(q) q_ddot = tau - h(q, q_dot), solved by Cholesky (Ep 3.9)."""
    h = rnea(chain, q, qd, np.zeros(chain.n), g, F_tip)
    return cho_solve(cho_factor(mass_matrix(chain, q)), np.asarray(tau, float) - h)


def com_positions(chain: Chain, q):
    """Every link's center of mass in {s}."""
    T = np.eye(4)
    out = []
    for i in range(chain.n):
        T = T @ matexp6(chain.S[:, i] * q[i])
        out.append((T @ chain.M_links[i])[:3, 3])
    return np.array(out)


def energy(chain: Chain, q, qd, g=GRAVITY):
    """Kinetic plus potential energy, (sum V_i^T G_i V_i / 2, -sum m_i g . p_i): equal to
    q_dot^T M q_dot / 2 for the kinetic part, but in one pass over the links."""
    V, T = np.zeros(6), 0.0
    for i in range(chain.n):
        V = adjoint(matexp6(-chain.A[:, i] * q[i]) @ chain.rel[i]) @ V + chain.A[:, i] * qd[i]
        T += 0.5 * V @ chain.G[i] @ V
    V_pot = -np.sum(chain.masses() * (com_positions(chain, q) @ np.asarray(g, float)))
    return T, V_pot


# ------------------------------------------------------------------------------------------ models


@dataclass
class Arm2R:
    """The planar two-link arm in a vertical plane: joints about z, angles from the +x axis, gravity
    along -y. Link i has mass m_i, its center lc_i from its joint, inertia I_i about that center."""
    L1: float = 1.0
    L2: float = 0.7
    m1: float = 1.0
    m2: float = 0.7
    lc1: float | None = None
    lc2: float | None = None
    I1: float | None = None
    I2: float | None = None
    g: float = 9.81

    def __post_init__(self):
        self.lc1 = self.L1 / 2 if self.lc1 is None else self.lc1
        self.lc2 = self.L2 / 2 if self.lc2 is None else self.lc2
        self.I1 = self.m1 * self.L1**2 / 12 if self.I1 is None else self.I1
        self.I2 = self.m2 * self.L2**2 / 12 if self.I2 is None else self.I2

    def M(self, q):
        c2 = np.cos(q[1])
        m11 = self.I1 + self.I2 + self.m1 * self.lc1**2 + self.m2 * (self.L1**2 + self.lc2**2 + 2 * self.L1 * self.lc2 * c2)
        m12 = self.I2 + self.m2 * (self.lc2**2 + self.L1 * self.lc2 * c2)
        m22 = self.I2 + self.m2 * self.lc2**2
        return np.array([[m11, m12], [m12, m22]])

    def C(self, q, qd):
        """The standard choice, from the Christoffel symbols: M_dot - 2C is skew-symmetric."""
        h = self.m2 * self.L1 * self.lc2 * np.sin(q[1])
        return np.array([[-h * qd[1], -h * (qd[0] + qd[1])], [h * qd[0], 0.0]])

    def gvec(self, q):
        c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
        return self.g * np.array([(self.m1 * self.lc1 + self.m2 * self.L1) * c1 + self.m2 * self.lc2 * c12,
                                  self.m2 * self.lc2 * c12])

    def tau(self, q, qd, qdd):
        return self.M(q) @ qdd + self.C(q, qd) @ qd + self.gvec(q)

    def qdd(self, q, qd, tau):
        return np.linalg.solve(self.M(q), tau - self.C(q, qd) @ qd - self.gvec(q))

    def fk(self, q):
        e = np.array([self.L1 * np.cos(q[0]), self.L1 * np.sin(q[0])])
        return e, e + self.L2 * np.array([np.cos(q[0] + q[1]), np.sin(q[0] + q[1])])

    def energy(self, q, qd):
        y1 = self.lc1 * np.sin(q[0])
        y2 = self.L1 * np.sin(q[0]) + self.lc2 * np.sin(q[0] + q[1])
        return 0.5 * qd @ self.M(q) @ qd, self.g * (self.m1 * y1 + self.m2 * y2)

    def chain(self) -> Chain:
        """The same arm as a Chain, for rnea: rods along x, gravity is then (0, -g, 0)."""
        def G(m, I):
            return spatial_inertia(m, np.diag([1e-6 * I + 1e-12, I, I]))
        M1 = np.eye(4)
        M1[0, 3] = self.lc1
        M2 = np.eye(4)
        M2[0, 3] = self.L1 + self.lc2
        Mt = np.eye(4)
        Mt[0, 3] = self.L1 + self.L2
        S = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 1, 0, -self.L1, 0]], float).T
        return Chain([M1, M2], [G(self.m1, self.I1), G(self.m2, self.I2)], S, Mt, ["upper arm", "forearm"])


UR5_MASSES = [3.7, 8.393, 2.275, 1.219, 1.219, 0.1879]    # kg, the UR5's public robot description
UR5_RADII = [0.06, 0.06, 0.05, 0.045, 0.045, 0.045]       # m, our cylinders


def ur5_like() -> Chain:
    """A UR5-like arm: the UR5's geometry (Ep 2.4) and published link masses, each link a uniform
    cylinder between its DH frames' origins. An approximation for the episodes, not the real arm."""
    M_tip, S = ur5()
    frames = dh_frames(UR5_DH, np.zeros(6))
    origins = [np.zeros(3)] + [F[:3, 3] for F in frames[:6]]
    M_links, G = [], []
    for i in range(6):
        a, b = origins[i], origins[i + 1]
        axis = b - a if np.linalg.norm(b - a) > 1e-9 else S[:3, i]
        h = max(np.linalg.norm(b - a), 0.05)
        T = np.eye(4)
        T[:3, 3] = (a + b) / 2
        M_links.append(T)
        G.append(spatial_inertia(UR5_MASSES[i], cylinder_inertia(UR5_MASSES[i], UR5_RADII[i], h, axis)))
    names = ["shoulder", "upper arm", "forearm", "wrist 1", "wrist 2", "wrist 3"]
    return Chain(M_links, G, S, M_tip, names)


# ------------------------------------------------------------------------------------------ MuJoCo


def mjcf(chain: Chain, gravity=GRAVITY, timestep=0.001, integrator="RK4", damping=0.0) -> str:
    """The chain as an MJCF model. Every body frame sits at the origin and coincides with {s} at home,
    so each joint's point and axis, and each center of mass and inertia, are written in {s}."""
    def f(v):
        return " ".join(f"{x:.12g}" for x in v)
    body = ""
    for i in reversed(range(chain.n)):
        w, v = chain.S[:3, i], chain.S[3:, i]
        p = np.cross(w, v)                                     # the point on the axis closest to the origin
        I = chain.G[i][:3, :3]
        m = chain.G[i][3, 3]
        c = chain.M_links[i][:3, 3]
        R = chain.M_links[i][:3, :3]
        I_s = R @ I @ R.T
        full = [I_s[0, 0], I_s[1, 1], I_s[2, 2], I_s[0, 1], I_s[0, 2], I_s[1, 2]]
        body = (f'<body name="link{i + 1}"><joint name="j{i + 1}" type="hinge" pos="{f(p)}" axis="{f(w)}" '
                f'damping="{damping}"/><inertial pos="{f(c)}" mass="{m:.12g}" fullinertia="{f(full)}"/>'
                + body + "</body>")
    return (f'<mujoco><compiler angle="radian"/><option gravity="{f(gravity)}" timestep="{timestep}" '
            f'integrator="{integrator}"/><worldbody>{body}</worldbody></mujoco>')
