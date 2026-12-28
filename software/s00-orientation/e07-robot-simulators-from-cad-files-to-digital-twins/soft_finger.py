"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
A soft finger has no joints: it bends everywhere. Finite elements, the way SOFA and similar simulators calculate it.

The finger is cut into small elements. Air stretches its upper half: alone, it would get longer by the share e, and the
lower half would stay as long as it is. Both are glued together, so the only way out is to bend. In every element, F
says how the material is stretched and turned; what the growth doesn't explain, F_e = F G^-1 with G = diag(1 + e, 1),
costs elastic energy (St. Venant and Kirchhoff):

    E = (F_e^T F_e - 1) / 2,     S = C : E,     W = E : S / 2

Newton's method moves all nodes until every force is zero. verify(): for a small e, the curvature is the one that
Timoshenko found in 1925 for two metal strips glued together, 3 e / (2 h) if both halves are alike.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

L, H, E, NU = 100.0, 20.0, 1.0, 0.45                                        # mm, mm, MPa, rubber
C = E / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])  # plane stress


def mesh(nx, ny):
    """Nine-node elements: nodes, and the nodes of each element."""
    X = np.stack(np.meshgrid(np.linspace(0, L, 2 * nx + 1), np.linspace(-H / 2, H / 2, 2 * ny + 1)), -1).reshape(-1, 2)
    w = 2 * nx + 1
    el = np.array([[(2 * j + b) * w + 2 * i + a for b in range(3) for a in range(3)]
                   for j in range(ny) for i in range(nx)])
    return X, el


def shapes():
    """Derivatives of the nine shape functions at the 3 x 3 Gauss points, and their weights, on [-1, 1]^2."""
    g, w = np.sqrt(0.6) * np.array([-1, 0, 1]), np.array([5, 8, 5]) / 9
    n = lambda s: np.array([s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2])
    d = lambda s: np.array([s - 0.5, -2 * s, s + 0.5])
    dN = [np.stack([np.outer(n(t), d(s)).ravel(), np.outer(d(t), n(s)).ravel()], 1) for t in g for s in g]
    return np.array(dN), np.outer(w, w).ravel()


def bend(X, el, grows, e, x, free, tol=1e-9):
    """Newton's method for the nodes' places x at the growth e: all elements (index e) and Gauss points (g) at once."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    dN, w = shapes()
    a, b = np.ptp(X[el[0]], axis=0) / 2                                       # half of an element's sides
    s = np.where(grows, 1 + e, 1.0)[:, None]
    g = dN / [a, b] / np.stack([s, 1 + 0 * s], -1)[:, :, None]                # (element, gauss, node, direction)
    w = w * a * b * s                                                        # (element, gauss)
    dof = np.stack([2 * el, 2 * el + 1], -1).reshape(len(el), 18)
    rows, cols = np.repeat(dof, 18, 1).ravel(), np.tile(dof, 18).ravel()
    for _ in range(40):
        F = np.einsum("enk,egnl->egkl", x[el], g)
        EE = (F.swapaxes(2, 3) @ F - np.eye(2)) / 2
        S = np.stack([EE[..., 0, 0], EE[..., 1, 1], 2 * EE[..., 0, 1]], -1) @ C
        B = np.zeros((*w.shape, 3, 18))
        for c in range(2):
            B[..., 0, c::2], B[..., 1, c::2] = F[..., c, 0, None] * g[..., 0], F[..., c, 1, None] * g[..., 1]
            B[..., 2, c::2] = F[..., c, 0, None] * g[..., 1] + F[..., c, 1, None] * g[..., 0]
        wB = w[..., None, None] * B
        r = np.bincount(dof.ravel(), np.einsum("egki,egk->ei", wB, S).ravel(), X.size)[free]
        if abs(r).max() < tol:
            return x
        K = (wB.swapaxes(2, 3) @ C @ B).sum(1)
        q = (w[..., None, None] * (g @ S[..., [[0, 2], [2, 1]]] @ g.swapaxes(2, 3))).sum(1)
        K[:, 0::2, 0::2] += q
        K[:, 1::2, 1::2] += q
        M = coo_matrix((K.ravel(), (rows, cols)), (X.size, X.size)).tocsr()[free][:, free]
        step = np.zeros(X.size)
        step[free] = spsolve(M.tocsc(), -r)
        x = x + step.reshape(-1, 2)
    raise RuntimeError("Newton's method didn't find a rest position")


def run(e, n, nx, ny):
    X, el = mesh(int(nx), 2 * int(ny))
    mid = X[el].mean(1)
    grows = mid[:, 1] > 0
    held = np.concatenate([2 * np.where(X[:, 0] == 0)[0], 2 * np.where((X[:, 0] == 0) & (X[:, 1] == 0))[0] + 1])
    free = np.setdiff1d(np.arange(X.size), held)
    frames = [X.copy()]
    for q in np.linspace(0, e, int(n) + 1)[1:]:
        start = 2 * frames[-1] - frames[-2] if len(frames) > 1 else X  # the last step once more is a good first guess
        frames.append(bend(X, el, grows, q, start, free))
    return {"X": X, "el": el, "grows": grows, "frames": np.array(frames), "e": np.linspace(0, e, int(n) + 1)}


def tip_angle(X, x):
    """How far the finger's end has turned [rad], measured on the middle line, away from both ends."""
    m = np.where(X[:, 1] == 0)[0]
    p = x[m]
    d = np.diff(p, axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    s = (X[m, 0][1:] + X[m, 0][:-1]) / 2
    k = (s > 0.25 * L) & (s < 0.75 * L)
    return np.polyfit(s[k], a[k], 1)[0] * L


def report(r, p):
    print(f"{len(r['el'])} elements, {len(r['X'])} nodes, {2 * len(r['X'])} unknowns")
    for k in range(0, len(r["e"]), max(1, len(r["e"]) // 5)):
        angle = abs(np.degrees(tip_angle(r["X"], r["frames"][k])))
        print(f"  the upper half wants to be {100 * r['e'][k]:4.1f} % longer: the finger bends by {angle:5.1f} degrees")


def plot(fig, r, p):
    ax = fig.subplots()
    for k in np.linspace(0, len(r["frames"]) - 1, 4).astype(int):
        x = r["frames"][k]
        for e in r["el"]:
            ax.plot(*x[e[[0, 1, 2, 5, 8, 7, 6, 3, 0]]].T, color=pl.STATE, lw=0.6)
    pl.equal(ax)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")


def verify(r, p):
    """Timoshenko's formula at a small growth; and twice as many elements bend by the same angle."""
    e = 0.002
    s = run(e, 1, p.nx, p.ny)
    k = abs(tip_angle(s["X"], s["frames"][-1])) / L
    assert abs(k / (1.5 * e / H) - 1) < 0.01, k / (1.5 * e / H)
    fine = run(p.e, p.n, 2 * p.nx, p.ny)
    assert abs(tip_angle(fine["X"], fine["frames"][-1]) / tip_angle(r["X"], r["frames"][-1]) - 1) < 0.005


EXPERIMENT = Experiment(
    "A soft finger", run, report, plot, verify=verify, figsize=(6.4, 4.6),
    params=[
        Param("e", 0.3, 0.01, 0.4, "", "how much longer the upper half wants to be"),
        Param("n", 30, 4, 80, "", "steps"),
        Param("nx", 20, 8, 60, "", "elements along the finger"),
        Param("ny", 2, 1, 4, "", "elements in each half"),
    ],
    tries=[("--e 0.1", "a third of the stretch: a third of the angle")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
