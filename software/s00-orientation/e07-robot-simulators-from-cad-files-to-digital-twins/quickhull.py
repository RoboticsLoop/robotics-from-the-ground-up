"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
From a mesh to its convex hull, the shape that a physics engine uses for contacts: Quickhull, step by step.

    1  take four points that lie far apart: the first hull, a tetrahedron
    2  give every other point to a face that it lies outside of; a point that is outside of no face is inside: forget it
    3  while a face has points outside:
    4      p = the point furthest outside of it
    5      the faces that p sees go away; the edge of the hole that they leave is the horizon
    6      connect p with every edge of the horizon: the new faces
    7      give the points of the old faces to the new ones; a point that is outside of none is inside: forget it

"Outside" means in front of the face: n . (p - a) > 0, with the face's normal n and one of its corners a.
The result is compared with Qhull, the program that MuJoCo uses, through SciPy.
"""

import numpy as np

from ball_in_cup import cup_body, handle_blocks, hull, solid
from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def plane(P, f):
    """The outward normal of the face f = (a, b, c) and its distance from the origin."""
    a, b, c = P[list(f)]
    n = np.cross(b - a, c - a)
    n = n / np.linalg.norm(n)
    return n, n @ a


def largest(d):
    """Where the largest of these distances is. The cup has many equal ones: the first of them counts, not the one that
    round-off makes a little larger, so every computer takes the same steps."""
    return int(np.round(d, 6).argmax())


def first_four(P):
    """Four points far apart: the two extreme ones, the furthest from their line, the furthest from that plane."""
    ends = [largest(side * x) for side in (-1, 1) for x in P.T]
    pairs = [(a, b) for a in ends for b in ends]
    i, j = pairs[largest([np.linalg.norm(P[a] - P[b]) for a, b in pairs])]
    u = (P[j] - P[i]) / np.linalg.norm(P[j] - P[i])
    w = P - P[i]
    k = largest(np.linalg.norm(w - np.outer(w @ u, u), axis=1))
    n = np.cross(P[j] - P[i], P[k] - P[i])
    m = largest(np.abs(w @ n) / np.linalg.norm(n))
    return (i, j, k, m) if (P[m] - P[i]) @ n < 0 else (i, k, j, m)  # so that the face i, j, k looks outward


def quickhull(P, eps=1e-9):
    """The hull's faces (corners as numbers of points, outward by the right-hand rule), and a note of every step."""
    i, j, k, m = map(int, first_four(P))
    faces, planes, outside = {}, {}, {}
    fresh = iter(range(10**9))

    def add(corners):
        f = next(fresh)
        faces[f], planes[f] = corners, plane(P, corners)
        return f

    def give(points, to):
        """Each point goes to the face of which it lies furthest outside; the others are inside and forgotten."""
        for f in to:
            outside[f] = []
        if not len(points):
            return
        for q, d in zip(points, np.stack([P[points] @ planes[f][0] - planes[f][1] for f in to], 1)):
            if d.max() > eps:
                outside[to[largest(d)]].append(int(q))

    new = [add(c) for c in ((i, j, k), (i, m, j), (j, m, k), (k, m, i))]
    give(np.array([q for q in range(len(P)) if q not in (i, j, k, m)]), new)
    left = sorted(q for f in outside for q in outside[f])
    log = [dict(p=-1, seen=[], horizon=[], faces=list(faces.values()), left=left)]
    while any(outside.values()):
        waiting = [g for g in outside if outside[g]]
        f = waiting[largest([max(P[outside[g]] @ planes[g][0] - planes[g][1]) for g in waiting])]
        p = outside[f][largest(P[outside[f]] @ planes[f][0])]
        seen = [g for g in faces if P[p] @ planes[g][0] - planes[g][1] > eps]
        edges = {(faces[g][a], faces[g][(a + 1) % 3]) for g in seen for a in range(3)}
        horizon = sorted((a, b) for a, b in edges if (b, a) not in edges)  # each between a seen and an unseen face
        old = np.array([q for g in seen for q in outside[g] if q != p], int)
        step = dict(p=p, face=faces[f], seen=[faces[g] for g in seen], horizon=horizon)
        for g in seen:
            del faces[g], planes[g], outside[g]
        give(old, [add((a, b, p)) for a, b in horizon])
        log.append(step | dict(faces=list(faces.values()), left=sorted(q for g in outside for q in outside[g])))
    return np.array(list(faces.values())), log


def volume(P, F):
    a, b, c = (P[F[:, k]] - P.mean(0) for k in range(3))
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def points(rings):
    """The corners of the cup and of its handle [mm], each one once (the blocks of the handle share corners)."""
    P = 1000 * np.concatenate([cup_body(rings)[0]] + handle_blocks())
    return P[np.sort(np.unique(P.round(6), axis=0, return_index=True)[1])]


def run(rings):
    P = points(rings)
    F, log = quickhull(P)
    return {"P": P, "F": F, "log": log}


def report(r, p):
    P, F, log = r["P"], r["F"], r["log"]
    print(f"{len(P)} points; four of them make the first tetrahedron, "
          f"and it already holds {len(P) - 4 - len(log[0]['left'])} of the others")
    for k in (1, 2, 3, 10, 50):
        if k < len(log):
            s = log[k]
            print(f"step {k:3d}: faces that the new point sees {len(s['seen']):2d}, "
                  f"edges of the horizon {len(s['horizon']):2d}, points still outside {len(s['left']):3d}")
    print(f"after {len(log) - 1} steps no point is outside: {len(np.unique(F))} points carry the hull, "
          f"{len(F)} triangles, {volume(P, F) / 1000:.1f} cm^3")
    glass = 1e6 * (solid(*cup_body(p.rings))[0] + sum(solid(*hull(b))[0] for b in handle_blocks()))
    print(f"the glass itself fills {glass:.1f} cm^3: the rest is air, in the hollow under a lid and around the handle")


def plot(fig, r, p):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    log = r["log"]
    for i, k in enumerate((0, 3, 12, len(log) - 1)):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        tri = r["P"][np.array(log[k]["faces"])]
        ax.add_collection3d(Poly3DCollection(tri, facecolor=pl.COMMAND, edgecolor=pl.MODEL, alpha=0.35, linewidth=0.5))
        q = r["P"][log[k]["left"]] if log[k]["left"] else np.empty((0, 3))
        ax.scatter(*q.T, s=4, color=pl.STATE)
        ax.set_xlim(-50, 70), ax.set_ylim(-60, 60), ax.set_zlim(0, 120)
        ax.set_axis_off()
        ax.set_title(f"step {k}: {len(q)} outside")


def verify(r, p):
    """The same corners and the same volume as Qhull; every point lies inside or on the hull; the surface is closed."""
    from scipy.spatial import ConvexHull
    P, F = r["P"], r["F"]
    H = ConvexHull(P)
    assert set(np.unique(F)) == set(H.vertices)
    assert abs(volume(P, F) / H.volume - 1) < 1e-9
    n = np.array([plane(P, f) for f in F], dtype=object)
    assert max((P @ a - b).max() for a, b in n) < 1e-6
    edges = [(f[k], f[(k + 1) % 3]) for f in F for k in range(3)]
    assert len(set(edges)) == len(edges) and all((b, a) in set(edges) for a, b in edges)
    assert len(np.unique(F)) - len(edges) // 2 + len(F) == 2                          # Euler: corners - edges + faces


EXPERIMENT = Experiment(
    "From a mesh to its convex hull", run, report, plot, verify=verify, figsize=(12.0, 3.6),
    params=[Param("rings", 96, 6, 96, "", "corners around the cup")],
    tries=[("--rings 12", "a cup with twelve corners around: fewer points, fewer steps, the same lid")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
