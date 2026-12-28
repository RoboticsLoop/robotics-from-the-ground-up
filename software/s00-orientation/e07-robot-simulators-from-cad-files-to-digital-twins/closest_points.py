"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
How close are two shapes? With convex shapes that's easy, with hollow ones it isn't.

GJK (Gilbert, Johnson and Keerthi, 1988) asks each shape one question, again and again: which of your corners is
furthest in this direction? In the plane, for two convex shapes A and B:

    v = any point of A minus any point of B
    repeat:
        a = the corner of A that is furthest along -v,  b = the corner of B that is furthest along v
        if v . v - v . (a - b) is (almost) 0:  |v| is the distance
        v = the point closest to the origin among all mixtures of the last few a - b

It never has to compare all corners of A with all corners of B, and it has no dead ends: the distance to a point is a
convex function, so in a convex shape the way to the closest point only goes downhill. A cup has dead ends. Here the
search walks along the inside of the cup, always downhill, and stops at the first point from which every step goes up.
"""

import numpy as np

from ball_in_cup import FLOOR, HEIGHT, R_OUT, WALL, cup_body, handle_blocks
from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def outline(points):
    """The convex outline of points in the plane, counterclockwise."""
    from scipy.spatial import ConvexHull
    return points[ConvexHull(points).vertices]


def finger(x, z, tilt):
    """The robot's finger from the side [mm]: 12 wide, 70 long, its tip at (x, z)."""
    c, s = np.cos(tilt), np.sin(tilt)
    return np.array([[-6, 0], [6, 0], [6, 70], [-6, 70]]) @ np.array([[c, s], [-s, c]]) + [x, z]


def closest_mixture(W):
    """Weights (none negative, together 1) of up to three points: their mixture lies closest to the origin."""
    best = None
    for keep in ([0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]):
        if keep[-1] >= len(W):
            continue
        w = W[keep]
        M = np.block([[w @ w.T, np.ones((len(w), 1))], [np.ones((1, len(w))), np.zeros((1, 1))]])
        lam = np.linalg.lstsq(M, np.append(np.zeros(len(w)), 1.0), rcond=None)[0][:-1]
        if (lam > -1e-12).all():
            d = np.linalg.norm(lam @ w)
            if best is None or d < best[0] - 1e-12:
                best = d, keep, lam
    return best


def gjk(A, B, start=(0, 0), eps=1e-9):
    """The distance between two convex shapes, the closest points, and a note of every step."""
    pairs = [start]
    log = []
    while True:
        W = np.array([A[i] - B[j] for i, j in pairs])
        d, keep, lam = closest_mixture(W)
        pairs = [pairs[k] for k in keep]
        on_a, on_b = (sum(c * S[p[q]] for c, p in zip(lam, pairs)) for q, S in ((0, A), (1, B)))
        v = on_a - on_b
        i, j = int((A @ -v).argmax()), int((B @ v).argmax())
        log.append(dict(a=on_a, b=on_b, d=d, ask=(i, j), pairs=list(pairs)))
        if d < eps or v @ v - v @ (A[i] - B[j]) <= eps * max(1, v @ v):
            return d, log
        pairs.append((i, j))


def by_force(A, B):
    """The same distance from every edge of one shape against every corner of the other."""
    def edge(p, a, b):
        u = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(p - a - u * (b - a))
    return min(edge(p, S[k - 1], S[k]) for S, T in ((A, B), (B, A)) for k in range(len(S)) for p in T)


def inside_of_cup(ds=0.25):
    """Points along the inside of the cup, from the rim on the right, over the floor, to the rim on the left [mm]."""
    r, h, f = 1000 * (R_OUT - WALL), 1000 * HEIGHT, 1000 * FLOOR
    legs = [((r, h), (r, f)), ((r, f), (-r, f)), ((-r, f), (-r, h))]
    out = [np.linspace(a, b, int(np.hypot(b[0] - a[0], b[1] - a[1]) / ds) + 1) for a, b in legs]
    return np.concatenate([out[0], out[1][1:], out[2][1:]])


def downhill(y, k):
    """Walk from place k to the neighbor that is closer, until there is none."""
    way = [k]
    while True:
        k = min((n for n in (k - 1, k, k + 1) if 0 <= n < len(y)), key=lambda n: y[n])
        if k == way[-1]:
            return way
        way.append(k)


def run(x, z, tilt, tip_x, tip_z):
    P = 1000 * np.concatenate([cup_body(96)[0]] + handle_blocks())
    A, B = finger(x, z, np.radians(tilt)), outline(P[:, [0, 2]])
    d, log = gjk(A, B, start=(3, 0))
    way = inside_of_cup()
    y = np.linalg.norm(way - [tip_x, tip_z], axis=1)
    return {"A": A, "B": B, "d": d, "log": log, "force": by_force(A, B), "way": way, "y": y, "walk": downhill(y, 40)}


def report(r, p):
    print("GJK, a finger beside the cup's hull: " + ", ".join(f"{s['d']:.1f}" for s in r["log"])
          + f" mm: {len(r['log']) - 1} step{'s' * (len(r['log']) != 2)}")
    print(f"every edge against every corner: {r['force']:.1f} mm" if r["d"] > 1e-6
          else "the two shapes overlap: their distance is 0")
    y, w = r["y"], r["walk"]
    print(f"a fingertip inside the cup: the walk starts at {y[w[0]]:.1f} mm and stops at {y[w[-1]]:.1f} mm; "
          f"the glass is {y.min():.1f} mm away")


def plot(fig, r, p):
    a1, a2, a3 = fig.subplots(1, 3)
    for S, c in ((r["A"], pl.COMMAND), (r["B"], pl.STATE)):
        a1.fill(*S.T, color=c, alpha=0.4)
    for s in r["log"]:
        a1.plot(*np.array([s["a"], s["b"]]).T, "o-", color=pl.MODEL, ms=3, lw=1)
    pl.equal(a1)
    a1.set_xlabel("x [mm]")
    a1.set_ylabel("z [mm]")
    a1.set_title("GJK: closer with every step")
    a2.plot(*r["way"].T, color=pl.STATE)
    a2.plot(p.tip_x, p.tip_z, "o", color=pl.COMMAND)
    a2.plot(*r["way"][r["walk"]].T, color=pl.TARGET, lw=4)
    pl.equal(a2)
    a2.set_xlabel("x [mm]")
    a2.set_title("inside the cup")
    a3.plot(0.25 * np.arange(len(r["y"])), r["y"], color=pl.STATE)
    a3.plot(0.25 * np.array(r["walk"]), r["y"][r["walk"]], color=pl.TARGET, lw=4)
    a3.set_xlabel("way along the inside [mm]")
    a3.set_ylabel("distance [mm]")
    a3.set_title("three valleys")


def verify(r, p):
    assert abs(r["d"] - r["force"]) < 1e-9
    d = [s["d"] for s in r["log"]]
    assert all(b < a for a, b in zip(d, d[1:]))                                   # every step comes closer
    rng = np.random.default_rng(0)                                                # and 200 other pairs of shapes
    for _ in range(200):
        A, B = (outline(rng.normal(c, 1.0, (12, 2))) for c in ((0, 0), rng.uniform(-8, 8, 2)))
        d, log = gjk(A, B)
        assert d < 1e-6 or abs(d - by_force(A, B)) < 1e-7
    r_in = 1000 * (R_OUT - WALL)
    assert abs(r["y"][r["walk"][-1]] - (r_in - p.tip_x)) < 0.01 and abs(r["y"].min() - (r_in + p.tip_x)) < 0.01


EXPERIMENT = Experiment(
    "The closest points", run, report, plot, verify=verify, figsize=(12.0, 4.2),
    params=[
        Param("x", -66.0, -120.0, -52.0, "mm", "the finger's tip beside the cup"),
        Param("z", 62.0, 0.0, 160.0, "mm", "its height"),
        Param("tilt", 24.0, -60.0, 60.0, "deg", "how far the finger leans"),
        Param("tip_x", -22.0, -34.0, 34.0, "mm", "a fingertip inside the cup"),
        Param("tip_z", 45.0, 10.0, 90.0, "mm", "its height"),
    ],
    tries=[
        ("--tip_x 20", "now the right wall is the closest one, and the same walk finds it"),
        ("--tilt 0", "a finger parallel to the wall"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
