"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
A mesh has no units, and no mass either: two ways to a cup that weighs far too much.

Units. A mesh file holds bare numbers. A cup drawn in millimeters and read in meters is s = 1000 times too long, so

    mass     m = density * volume              grows with s^3
    inertia  I = sum of m r^2                  grows with s^5

Mass. Asked for the mass of a hollow mesh, a simulator may count the hollow as well. MuJoCo has several ways to count
(the mesh's setting "inertia"): "exact" follows the surface, "convex" fills the convex hull, and "legacy", its default
in version 4.2, adds up pyramids without a sign, and so counts parts of the hollow more than once.
"""

import numpy as np

from ball_in_cup import cup_body, cup_mass, numbers, solid
from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

WAYS = ("exact", "convex", "legacy")


def cup_in_mujoco(s=1.0, scale=1.0, density=1000.0, way="exact"):
    """Mass [kg] and largest moment of inertia [kg m^2] that MuJoCo gives to the cup, drawn s times too large."""
    import mujoco
    V, F = cup_body(64)
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><asset><mesh name="cup" vertex="{numbers(V * s)}" face="{numbers(F)}"
      scale="{scale} {scale} {scale}" inertia="{way}"/></asset><worldbody><body><freejoint/>
      <geom type="mesh" mesh="cup" density="{density}"/></body></worldbody></mujoco>""")
    return float(m.body_mass[1]), float(m.body_inertia[1].max())


def run(s, density):
    V, F = cup_body(64)
    vol, _, J = solid(V, F)
    out = {"by_hand": (density * vol, density * np.linalg.eigvalsh(J).max())}
    out["read in m"] = cup_in_mujoco(s, 1.0, density)
    out["with its scale"] = cup_in_mujoco(s, 1 / s, density)
    out["ways"] = {w: cup_in_mujoco(1.0, 1.0, density, w) for w in WAYS}
    out["mug"] = cup_mass()[0]                       # in glass, with its handle
    return out


def report(r, p):
    m, I = r["by_hand"]
    print(f"the cup without its handle: {1000 * m:.0f} g, largest inertia {I:.3g} kg m^2")
    for name in ("read in m", "with its scale"):
        M, J = r[name]
        print(f"  drawn {p.s:g} times too large, {name:15s} {M:10.4g} kg, {M / m:.4g} times;  "
              f"inertia {J:9.3g}, {J / I:.4g} times")
    big = r["mug"] * p.s**3
    print(f"the glass cup with its handle, {1000 * r['mug']:.0f} g, becomes one of "
          + (f"{big / 1000:,.0f} tonnes" if big > 1e4 else f"{big:,.0f} kg" if big > 100 else f"{big:.3g} kg"))
    print("asked for the mass of the hollow mesh, MuJoCo says:")
    for w, (M, J) in r["ways"].items():
        print(f"  {w:7s} {1000 * M:6.0f} g, {M / m:.2f} times the right mass")


def plot(fig, r, p):
    a1, a2 = fig.subplots(1, 2)
    s = np.array([1, 10, 100, 1000.0])
    a1.loglog(s, s**3, color=pl.COMMAND, label="mass, $s^3$")
    a1.loglog(s, s**5, color=pl.TARGET, label="inertia, $s^5$")
    m, I = r["by_hand"]
    M, J = r["read in m"]
    a1.plot([p.s, p.s], [M / m, J / I], "o", color=pl.MODEL, label="MuJoCo")
    a1.set_xlabel("how much too large the mesh is")
    a1.set_ylabel("times the right value")
    a1.legend()
    a2.bar(list(r["ways"]), [1000 * r["ways"][w][0] for w in r["ways"]], color=pl.COMMAND)
    a2.axhline(1000 * m, color=pl.STATE, ls="--", label="right")
    a2.set_ylabel("mass of the hollow cup [g]")
    a2.legend()


def verify(r, p):
    (m, I), (M, J), (m1, I1) = r["by_hand"], r["read in m"], r["with its scale"]
    assert abs(M / m / p.s**3 - 1) < 1e-3 and abs(J / I / p.s**5 - 1) < 1e-3
    assert abs(m1 / m - 1) < 1e-3 and abs(I1 / I - 1) < 1e-3
    assert abs(r["ways"]["exact"][0] / m - 1) < 1e-3 and r["ways"]["legacy"][0] > 6 * m


EXPERIMENT = Experiment(
    "A cup in the wrong units", run, report, plot, verify=verify, figsize=(10.0, 4.4), needs=("mujoco",),
    params=[
        Param("s", 1000.0, 1.0, 1000.0, "", "how many times too large the mesh is read"),
        Param("density", 1000.0, 100.0, 8000.0, "kg/m^3", "density of the material"),
    ],
    tries=[
        ("--s 25.4", "drawn in millimeters, read in inches: 16,387 times the mass, 10.57 million times the inertia"),
        ("--s 10", "drawn in millimeters, read in centimeters: 1000 times the mass, 100,000 times the inertia"),
        ("--density 2500", "a glass cup: 277 g without its handle, and 1746 g in MuJoCo's default way"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
