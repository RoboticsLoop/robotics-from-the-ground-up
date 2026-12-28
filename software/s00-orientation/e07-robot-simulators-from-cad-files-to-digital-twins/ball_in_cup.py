"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
Drop a ball into a cup. It stops in mid-air, on a lid that nobody drew.

The cup is one mesh, a glass cup of 80 mm by 95 mm with a handle. For contacts MuJoCo replaces every mesh by its convex
hull, the shape that a rubber skin around it would take, and the hull of a cup is closed on top. So the ball rests at

    z = height of the cup + radius of the ball

Cut into convex pieces (staves for the wall, a floor, a few blocks for the handle), the cup is open again, and the ball
rests on its floor. The contacts are a little soft, so in both cases the ball sinks in by a fraction of a millimeter.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

R_OUT, WALL, HEIGHT, FLOOR = 0.040, 0.004, 0.095, 0.005  # the cup [m]
HANDLE = dict(r=0.026, thick=0.009, wide=0.013, z=0.050)  # half a ring on its side: its radius, its bar, its height
GLASS = 2500.0  # kg/m^3


def ring(r, z, n, a0=0.0):
    a = a0 + 2 * np.pi * np.arange(n) / n
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1)


def cup_body(n=96):
    """The cup without its handle, a closed surface: vertices [m] and triangles (outward by the right-hand rule)."""
    r_in = R_OUT - WALL
    V = np.concatenate([ring(R_OUT, 0, n), ring(R_OUT, HEIGHT, n), ring(r_in, HEIGHT, n), ring(r_in, FLOOR, n),
                        [[0, 0, 0], [0, 0, FLOOR]]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    F = []
    for a, b in ((0, 1), (1, 2), (2, 3)):  # the outside, the rim, the inside
        F += [np.stack([a * n + i, a * n + j, b * n + j], 1), np.stack([a * n + i, b * n + j, b * n + i], 1)]
    F += [np.stack([np.full(n, 4 * n), j, i], 1), np.stack([np.full(n, 4 * n + 1), 3 * n + i, 3 * n + j], 1)]
    return V, np.concatenate(F)


def handle_blocks(k=8):
    """The handle: half a ring of k straight blocks in the x-z plane, on the +x side. Each is convex (8 corners)."""
    h, out = HANDLE, []
    a = np.linspace(-np.pi / 2, np.pi / 2, k + 1)
    x0 = R_OUT - 0.0015  # its ends reach a little into the wall
    for u, v in zip(a[:-1], a[1:]):
        c = []
        for w in (u, v):
            for r in (h["r"] - h["thick"] / 2, h["r"] + h["thick"] / 2):
                for y in (-h["wide"] / 2, h["wide"] / 2):
                    c.append([x0 + r * np.cos(w), y, h["z"] + r * np.sin(w)])
        out.append(np.array(c))
    return out


def wall_staves(n=24):
    """The wall in n staves and the floor: convex pieces that leave the cup open. Each stave has 8 corners."""
    r_in, out = R_OUT - WALL, []
    a = 2 * np.pi * np.arange(n + 1) / n
    for u, v in zip(a[:-1], a[1:]):
        out.append(np.array([[r * np.cos(w), r * np.sin(w), z]
                             for w in (u, v) for r in (r_in, R_OUT) for z in (0, HEIGHT)]))
    return out + [np.concatenate([ring(r_in, 0, n), ring(r_in, FLOOR, n)])]


def hull(points):
    """The convex hull's corners and triangles, outward."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(points)
    F = h.simplices.copy()
    c = points.mean(0)
    for f in F:
        if np.dot(np.cross(points[f[1]] - points[f[0]], points[f[2]] - points[f[0]]), points[f[0]] - c) < 0:
            f[1], f[2] = f[2], f[1]
    return points, F


def solid(V, F):
    """Volume, center and inertia about the center (for a density of 1) of a closed surface, from its triangles."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    d = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = d.sum() / 6
    com = (d[:, None] * (a + b + c)).sum(0) / 24 / vol
    s = a + b + c
    S = sum(np.einsum("k,ki,kj->ij", d, q, q) for q in (a, b, c, s))
    S = S / 120 - vol * np.outer(com, com)
    return vol, com, np.trace(S) * np.eye(3) - S


def cup_mass():
    """Mass, center and inertia of the cup and its handle, in glass, from the exact pieces."""
    parts = [solid(*cup_body())] + [solid(*hull(p)) for p in handle_blocks()]
    m = np.array([GLASS * v for v, _, _ in parts])
    com = (m[:, None] * np.array([c for _, c, _ in parts])).sum(0) / m.sum()
    I = np.zeros((3, 3))
    for mi, (v, c, J) in zip(m, parts):
        d = c - com
        I += GLASS * J + mi * (d @ d * np.eye(3) - np.outer(d, d))
    return m.sum(), com, I


def numbers(A):
    return " ".join(f"{x:.6g}" for x in np.asarray(A).ravel())


def world(pieces, r_ball, m_ball, x0, drop, dt=0.0005):
    """The table, the cup (pieces = 0: one mesh; else that many staves) and the ball, as MuJoCo's MJCF."""
    m, com, I = cup_mass()
    V, F = cup_body()
    H = np.concatenate([V] + handle_blocks())  # one mesh: the cup with its handle
    parts = [H] if pieces == 0 else wall_staves(pieces) + handle_blocks()
    mesh = "".join(f'<mesh name="p{k}" vertex="{numbers(p)}"/>' for k, p in enumerate(parts))
    geom = "".join(f'<geom type="mesh" mesh="p{k}"/>' for k in range(len(parts)))
    full = numbers([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
    return f"""<mujoco><option timestep="{dt}" integrator="implicitfast" cone="elliptic"/>
  <default><geom solref="0.004 0.35" solimp="0.98 0.999 0.0005" friction="0.5 0.002 0.0002" condim="6"/></default>
  <asset>{mesh}</asset>
  <worldbody><geom name="table" type="plane" size="1 1 0.1"/>
    <body name="cup"><freejoint/><inertial pos="{numbers(com)}" mass="{m:.6g}" fullinertia="{full}"/>{geom}</body>
    <body name="ball" pos="{x0} 0 {HEIGHT + r_ball + drop}"><freejoint/>
      <geom type="sphere" size="{r_ball}" mass="{m_ball}"/></body>
  </worldbody></mujoco>"""


def fall(xml, t_end):
    """The ball's center and the cup's pose over time."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    n = int(round(t_end / m.opt.timestep))
    ball, cup = np.empty((n + 1, 3)), np.empty((n + 1, 7))
    mujoco.mj_forward(m, d)
    for k in range(n + 1):
        ball[k], cup[k] = d.body("ball").xpos, d.body("cup").xpos.tolist() + d.body("cup").xquat.tolist()
        mujoco.mj_step(m, d)
    return {"t": np.arange(n + 1) * m.opt.timestep, "ball": ball, "cup": cup}


def run(pieces, r_ball, m_ball, x0, drop, t_end):
    r = r_ball / 1000
    out = {"lid": fall(world(0, r, m_ball, x0 / 1000, drop / 1000), t_end)}
    out["open"] = fall(world(pieces, r, m_ball, x0 / 1000, drop / 1000), t_end)
    out["n"] = pieces + 1 + len(handle_blocks())
    out["mass"] = cup_mass()[0]
    return out


def lies(z, r_ball, high):
    """What carries the ball at the end, by the height of its center [mm], and the height that this should give."""
    for name, under in ((high, 1000 * HEIGHT), ("on the floor", 1000 * FLOOR), ("on the table, beside the cup", 0.0)):
        if np.abs(z - under - r_ball).max() < 0.5:
            return f"{name}: {under + r_ball:g}"
    return "still on its way"


def report(r, p):
    print(f"a glass cup of {1000 * r['mass']:.0f} g, and a ball with a radius of {p.r_ball:g} mm")
    for name, k, high in (("one mesh:", "lid", "on a lid"), (f"{r['n']} convex pieces:", "open", "on the rim")):
        z = 1000 * r[k]["ball"][-20:, 2]
        print(f"the cup as {name:17s} the ball's center ends at {z[-1]:5.1f} mm ({lies(z, p.r_ball, high)})")


def plot(fig, r, p):
    a1, a2 = fig.subplots(1, 2, width_ratios=(1, 1.4))
    for ax_z, name, c in ((r["lid"], "one mesh", pl.TARGET), (r["open"], "convex pieces", pl.STATE)):
        a2.plot(ax_z["t"], 1000 * ax_z["ball"][:, 2], color=c, label=name)
    a2.axhline(1000 * HEIGHT + p.r_ball, color=pl.MODEL, ls="--", lw=1)
    a2.axhline(1000 * FLOOR + p.r_ball, color=pl.MODEL, ls="--", lw=1)
    a2.set_xlabel("time [s]")
    a2.set_ylabel("height of the ball's center [mm]")
    a2.legend()
    r_, i = 1000 * R_OUT, 1000 * (R_OUT - WALL)
    h, f = 1000 * HEIGHT, 1000 * FLOOR
    a1.fill([-r_, r_, r_, i, i, -i, -i, -r_], [0, 0, h, h, f, f, h, h], color=pl.MODEL, alpha=0.6)
    for name, c in (("lid", pl.TARGET), ("open", pl.STATE)):
        x, _, z = 1000 * r[name]["ball"][-1]
        a1.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle((x, z), p.r_ball, color=c))
    pl.equal(a1)
    a1.set_xlabel("x [mm]")
    a1.set_ylabel("height [mm]")
    a1.set_title("where the ball ends")


def verify(r, p):
    """Both heights within half a millimeter of what the drawing says, and the ball at rest."""
    for name, z in (("lid", HEIGHT), ("open", FLOOR)):
        b = r[name]["ball"]
        assert abs(1000 * (b[-1, 2] - z) - p.r_ball) < 0.5, (name, b[-1])
        assert np.abs(b[-200:, 2] - b[-1, 2]).max() < 1e-4, name
    m = cup_mass()[0]
    exact = np.pi * (R_OUT**2 * HEIGHT - (R_OUT - WALL) ** 2 * (HEIGHT - FLOOR)) * GLASS  # the cup without its handle
    assert abs(solid(*cup_body())[0] * GLASS / exact - 1) < 2e-3 and m > exact


EXPERIMENT = Experiment(
    "A ball falls into a cup", run, report, plot, verify=verify, figsize=(10.0, 4.4),
    params=[
        Param("pieces", 24, 6, 64, "", "staves that the wall is cut into"),
        Param("r_ball", 12.0, 4.0, 30.0, "mm", "radius of the ball"),
        Param("m_ball", 0.02, 0.002, 0.2, "kg", "mass of the ball"),
        Param("x0", 6.0, 0.0, 60.0, "mm", "how far from the cup's axis it falls"),
        Param("drop", 120.0, 10.0, 400.0, "mm", "height above the rim"),
        Param("t_end", 3.0, 1.0, 8.0, "s", "simulated time"),
    ],
    tries=[
        ("--r_ball 30", "a ball of 60 mm: it fits into the cup, and still the one mesh keeps it out"),
        ("--pieces 6", "six staves: a coarse cup, but an open one"),
        ("--drop 300", "from higher up: it bounces longer, and ends in the same two places"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
