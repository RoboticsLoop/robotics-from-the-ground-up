"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
One friction number, five answers: a box of 10 cm slides over a floor, and the box and the floor have a number each.

Friction belongs to a pair of materials, but a file gives every body its own number, a and b. So each engine makes one
number out of the two, by a rule of its own (their defaults in December 2026):

    MuJoCo   the larger one       max(a, b)
    PhysX    the average          (a + b) / 2
    Drake    the harmonic mean    2 a b / (a + b)
    DART     the smaller one      min(a, b)
    Bullet   the product          a b

A box let go with speed v slides v^2 / (2 mu g). Here MuJoCo simulates it five times, once with the number of each rule,
so everything but the rule stays the same.
"""

import numpy as np

from rfgu.experiment import Experiment, Param

G = 9.81  # m/s^2
RULES = {
    "MuJoCo": ("the larger one", max),
    "PhysX": ("the average", lambda a, b: (a + b) / 2),
    "Drake": ("the harmonic mean", lambda a, b: 2 * a * b / (a + b) if a + b else 0.0),
    "DART": ("the smaller one", min),
    "Bullet": ("the product", lambda a, b: a * b),
}


def slide(v, a=None, b=None, mu=None, dt=0.001):
    """A box of 10 cm starts with speed v: its way at every step [m], and how far it tips at most [deg].
    MuJoCo combines a and b, unless the pair has its own mu."""
    import mujoco
    pair = f'<pair geom1="floor" geom2="box" condim="3" friction="{mu} {mu} 0.005 0.0001 0.0001"/>' if mu else ""
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep="{dt}" cone="elliptic" impratio="10"/><worldbody>
      <geom name="floor" type="plane" size="5 5 0.1" friction="{b or 1}"/>
      <body pos="0 0 0.05"><freejoint/>
        <geom name="box" type="box" size="0.05 0.05 0.05" mass="1" friction="{a or 1}"/></body>
      </worldbody><contact>{pair}</contact></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, 300)  # let it settle
    x0, x, up = d.qpos[0], [0.0], 1.0
    d.qvel[0] = v
    while len(x) < 200000 and (d.qvel[0] > 1e-4 or len(x) < 10):
        mujoco.mj_step(m, d)
        x.append(d.qpos[0] - x0)
        up = min(up, d.xmat[1, 8])  # how much the box's own z axis points up
    return np.array(x), np.degrees(np.arccos(up))


def run(a, b, v):
    out = {}
    for name, (_, rule) in RULES.items():
        mu = rule(a, b)
        x, tips = slide(v, mu=mu)
        out[name] = {"mu": mu, "x": x, "tips": tips, "by_hand": v**2 / (2 * mu * G)}
    out["check"] = slide(v, a, b)[0][-1]              # MuJoCo combines the two by itself
    return out


def report(r, p):
    print(f"box {p.a:g}, floor {p.b:g}, {p.v:g} m/s")
    for name, (words, _) in RULES.items():
        q = r[name]
        print(f"  {name:7s} takes {words:18s} mu = {q['mu']:.2f}: "
              f"the box stops after {1000 * q['x'][-1]:5.0f} mm (by hand {1000 * q['by_hand']:5.0f})"
              + (f", and tips by up to {q['tips']:.0f} deg" if q["tips"] > 3 else ""))
    print(f"MuJoCo, left to combine them by itself: {1000 * r['check']:.0f} mm")
    if any(r[name]["tips"] > 3 for name in RULES):
        print("the formula is for a box that slides flat on the floor: one that tips may stop somewhere else")


def plot(fig, r, p):
    ax = fig.add_subplot()
    for name in RULES:
        x = r[name]["x"]
        ax.plot(np.arange(len(x)) * 0.001, 1000 * x, label=f"{name}, {r[name]['mu']:.2f}")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("how far the box has slid [mm]")
    ax.legend()


def verify(r, p):
    """Every simulated distance within 2 percent of v^2 / (2 mu g), and MuJoCo's own rule is the larger one."""
    for name in RULES:
        q = r[name]
        assert abs(q["x"][-1] / q["by_hand"] - 1) < 0.02, (name, q["x"][-1], q["by_hand"])
    assert abs(r["check"] - r["MuJoCo"]["x"][-1]) < 1e-3
    assert [round(1000 * r[n]["by_hand"]) for n in RULES] == [64, 102, 159, 255, 319]


EXPERIMENT = Experiment(
    "One friction number, five answers", run, report, plot, verify=verify, figsize=(8.0, 4.4), needs=("mujoco",),
    params=[
        Param("a", 0.8, 0.05, 1.0, "", "friction number of the box"),
        Param("b", 0.2, 0.05, 1.0, "", "friction number of the floor"),
        Param("v", 1.0, 0.2, 3.0, "m/s", "speed of the box at the start"),
    ],
    tries=[
        ("--a 0.5 --b 0.5", "two equal numbers: four rules agree, and only the product goes its own way"),
        ("--a 1 --b 1", "both equal to one: all five agree, a good way to compare two engines"),
        ("--b 0.05", "ice: from 64 mm to more than 1.2 m"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
