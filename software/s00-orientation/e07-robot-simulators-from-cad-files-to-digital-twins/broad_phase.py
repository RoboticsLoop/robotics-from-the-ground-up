"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
Which parts may touch? A physics engine first asks their envelopes, simple shapes around them, and not their triangles.

1  The forearm in five envelopes. How much of each is arm, and how much is air?

       sphere    one distance between two centers says whether two of them touch
       AABB      the axis-aligned bounding box: six comparisons
       capsule   all points within a radius r of a line: one distance between two lines
       OBB       the oriented bounding box, which turns with the part: up to 15 directions have to be tested
       hull      the convex hull, the tightest envelope without a hollow

2  Sweep and prune. Eleven parts, the arm's ten and a cup, make 55 pairs. Sort the ends of their boxes along x and walk
   along them once: two boxes can only touch if one opens before the other one closes. Then compare y and z.
"""

from functools import lru_cache

import numpy as np

from ball_in_cup import cup_body, handle_blocks
from rfgu import plotting as pl
from rfgu import robots
from rfgu.experiment import Experiment, Param

# the hand at the cup, as in the video: angles [rad], fingers [m]
POSE = (0.0825, 0.5144, 0.4385, 0.0, -0.9529, 0.0824, 0.0253, 0.0252)
CUP = (0.4599, 0.0018, 0.0)


def obj(file):
    """Corners and triangles of a mesh file."""
    V, F = [], []
    for row in file.read_text().splitlines():
        w = row.split()
        if w[:1] == ["v"]:
            V.append([float(x) for x in w[1:4]])
        elif w[:1] == ["f"]:
            q = [int(x.split("/")[0]) - 1 for x in w[1:]]
            F += [(q[0], q[i], q[i + 1]) for i in range(1, len(q) - 1)]
    return np.array(V), np.array(F)


@lru_cache
def link(name):
    """The meshes of one of the arm's links."""
    return [obj(f) for f in sorted((robots.FOLDER / "arm6" / "meshes").glob(f"{name}_*.obj"))]


def inside(V, F, q):
    """Which of the points q lie inside closed shells: straight up from them, leaving one counts 1, entering one -1."""
    order = q[:, 1].argsort()
    x, y, z = q[order].T
    count = np.zeros(len(q), int)
    for a, b, c in V[F]:
        near = slice(*np.searchsorted(y, (min(a[1], b[1], c[1]), max(a[1], b[1], c[1]))))
        u, v, dx, dy = b - a, c - a, x[near] - a[0], y[near] - a[1]
        area = u[0] * v[1] - u[1] * v[0]  # seen from above: positive if the triangle faces up
        if area:
            m, k = (dx * v[1] - dy * v[0]) / area, (u[0] * dy - u[1] * dx) / area
            hit = (m > 0) & (k > 0) & (m + k < 1) & (a[2] + m * u[2] + k * v[2] > z[near])
            count[near] += int(np.sign(area)) * hit
    answer = np.empty(len(q), bool)
    answer[order] = count != 0
    return answer


def solid_volume(meshes, n, seed=0):
    """The volume of closed meshes that overlap: the share of random points that lie inside one of them."""
    P = np.concatenate([V for V, _ in meshes])
    lo, size = P.min(0), np.ptp(P, axis=0)
    q = lo + size * np.random.default_rng(seed).random((n, 3))
    return np.any([inside(V, F, q) for V, F in meshes], axis=0).mean() * size.prod()


def ball_around(P, n=20000):
    """The smallest ball around the points: step toward the furthest one, less and less."""
    c = P.mean(0)
    for k in range(n):
        c = c + (P[np.linalg.norm(P - c, axis=1).argmax()] - c) / (k + 2)
    return c, np.linalg.norm(P - c, axis=1).max()


def capsule_around(P):
    """The smallest capsule along the link's own x axis: its radius and the two ends of its line."""
    rho = np.hypot(P[:, 1], P[:, 2])
    best = None
    for r in np.linspace(rho.max(), 1.3 * rho.max(), 61):
        h = np.sqrt(r * r - rho * rho)
        a, b = (P[:, 0] + h).min(), (P[:, 0] - h).max()
        v = np.pi * r * r * max(0.0, b - a) + 4 / 3 * np.pi * r**3
        if best is None or v < best[0]:
            best = v, r, a, max(a, b)
    return best


def envelopes(tilt, n):
    from scipy.spatial import ConvexHull
    meshes = link("forearm")
    P = np.concatenate([V for V, _ in meshes])
    c, s = np.cos(tilt), np.sin(tilt)
    turned = P @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])           # about the elbow's axis, y
    arm = solid_volume(meshes, n)
    (center, r), cap = ball_around(P), capsule_around(P)
    size = {"sphere": 4 / 3 * np.pi * r**3, "AABB": np.ptp(turned, axis=0).prod(), "capsule": cap[0],
            "OBB": np.ptp(P, axis=0).prod(), "hull": ConvexHull(P).volume}
    return {"arm": arm, "size": size, "center": center, "r": r, "capsule": cap[1:], "P": P, "turned": turned}


def boxes(q):
    """The axis-aligned box of every part in the arm's pose q: names, low and high corners, and who hangs on whom."""
    import mujoco
    m = robots.load("arm6", "arm6.xml")
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    names, lo, hi = [], [], []
    for i in range(1, m.nbody):
        P = np.concatenate([V for V, _ in link(m.body(i).name)]) @ d.xmat[i].reshape(3, 3).T + d.xpos[i]
        names.append(m.body(i).name), lo.append(P.min(0)), hi.append(P.max(0))
    P = np.concatenate([cup_body(96)[0]] + handle_blocks()) + CUP
    neighbors = {frozenset((m.body(i).name, m.body(m.body_parentid[i]).name)) for i in range(2, m.nbody)}
    return names + ["cup"], np.array(lo + [P.min(0)]), np.array(hi + [P.max(0)]), neighbors


def sweep(lo, hi):
    """All pairs whose intervals overlap, found in one walk along the sorted ends."""
    ends = sorted([(x, 0, i) for i, x in enumerate(lo)] + [(x, 1, i) for i, x in enumerate(hi)])
    open_, pairs = [], []
    for _, closes, i in ends:
        if closes:
            open_.remove(i)
        else:
            pairs += [(min(i, j), max(i, j)) for j in open_]
            open_.append(i)
    return pairs


def run(tilt, n, gripped):
    q = np.array(POSE)
    q[6:] = gripped / 1000
    names, lo, hi, neighbors = boxes(q)
    on_x = sweep(lo[:, 0], hi[:, 0])
    in_3d = [(i, j) for i, j in on_x if all(lo[i, k] <= hi[j, k] and lo[j, k] <= hi[i, k] for k in (1, 2))]
    last = [(i, j) for i, j in in_3d if frozenset((names[i], names[j])) not in neighbors]
    env = envelopes(np.radians(tilt), int(n))
    return {"env": env, "names": names, "lo": lo, "hi": hi, "x": on_x, "3d": in_3d, "last": last}


def report(r, p):
    e, k = r["env"], len(r["names"])
    print(f"the forearm is {1e6 * e['arm']:.0f} cm^3 of arm; how much of each envelope is that?")
    for name, v in e["size"].items():
        print(f"  {name:8s} {1e6 * v:7.0f} cm^3   {100 * e['arm'] / v:3.0f} % arm")
    print(f"{k} parts, {k * (k - 1) // 2} pairs; along x {len(r['x'])} of them overlap, "
          f"in all three directions {len(r['3d'])};")
    print(f"without the neighbors in the arm {len(r['last'])}: "
          + ", ".join(f"{r['names'][i]} and {r['names'][j]}" for i, j in r["last"]))
    tri = {name: sum(len(F) for _, F in link(name)) for name in ("finger_right", "forearm")}
    cup = len(cup_body(96)[1]) + 12 * len(handle_blocks())
    print(f"every triangle of the cup against every one of a finger: "
          f"{cup} x {tri['finger_right']} = {cup * tri['finger_right']} tests")


def plot(fig, r, p):
    a1, a2 = fig.subplots(1, 2, width_ratios=(1, 1.6))
    e = r["env"]
    a1.barh(list(e["size"]), [100 * e["arm"] / v for v in e["size"].values()], color=pl.COMMAND)
    a1.set_xlabel("arm in the envelope [%]")
    from matplotlib.patches import Rectangle
    for k, (name, lo, hi) in enumerate(zip(r["names"], r["lo"], r["hi"])):
        color = pl.TARGET if name == "cup" else pl.STATE
        a2.add_patch(Rectangle(lo[[0, 2]], *(hi - lo)[[0, 2]], fill=False, color=color))
        a2.plot([lo[0], hi[0]], [-0.05 - 0.03 * k] * 2, color=pl.STATE if name != "cup" else pl.TARGET, lw=3)
        a2.text(hi[0] + 0.01, -0.05 - 0.03 * k, name, va="center", fontsize=7)
    a2.autoscale()
    pl.equal(a2)
    a2.set_xlabel("x [m]")
    a2.set_title("the boxes from the side, and their intervals along x")


def verify(r, p):
    lo, hi, k = r["lo"], r["hi"], len(r["names"])
    by_force = {(i, j) for i in range(k) for j in range(i + 1, k) if lo[i, 0] <= hi[j, 0] and lo[j, 0] <= hi[i, 0]}
    assert set(r["x"]) == by_force and len(r["x"]) == len(by_force)
    e = r["env"]
    assert (np.linalg.norm(e["P"] - e["center"], axis=1) <= e["r"] + 1e-12).all()  # the ball holds every point
    rad, a, b = e["capsule"]
    d = np.linalg.norm(e["P"] - np.stack([np.clip(e["P"][:, 0], a, b), 0 * e["P"][:, 0], 0 * e["P"][:, 0]], 1), axis=1)
    assert (d <= rad + 1e-9).all()  # and so does the capsule
    s = e["size"]
    assert s["sphere"] > s["AABB"] > s["capsule"] > s["OBB"] > s["hull"] > e["arm"]
    assert {(r["names"][i], r["names"][j]) for i, j in r["last"]} == {("finger_left", "cup"), ("finger_right", "cup")}


EXPERIMENT = Experiment(
    "Which parts may touch?", run, report, plot, verify=verify, figsize=(11.0, 4.6),
    params=[
        Param("tilt", 40.0, 0.0, 90.0, "deg", "how far the forearm is turned for its AABB"),
        Param("n", 40000, 2000, 200000, "", "random points that measure the arm's volume"),
        Param("gripped", 25.3, 0.0, 29.0, "mm", "how far each finger has closed"),
    ],
    tries=[("--tilt 0", "with the forearm parallel to an axis, the AABB is as good as the OBB")],
)

if __name__ == "__main__":
    EXPERIMENT.main()
