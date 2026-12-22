"""Robotics from the Ground Up - Episode 0.2, "Anatomy of a Robot: Meet the Cast"
Count the degrees of freedom of any mechanism with Grubler's formula, and compare it with the cast.

    dof = m (N - 1 - J) + (f_1 + f_2 + ... + f_J)

    m    3 for a mechanism that moves in a plane, 6 for one that moves in space
    N    number of links, counting the ground as one link
    J    number of joints
    f_i  freedoms that joint i allows: 1 for a hinge or a slider, 2 for a universal joint,
         3 for a ball joint

A wheel that can't slip sideways takes away no degree of freedom: a car can still reach any place and
face any way. But at any instant it takes away a direction to move in, so it is counted apart, as a
nonholonomic constraint. A robot is fully actuated when its motors can push it in every direction it
can move in at that instant, and underactuated when they can't.

Pick one of the episode's robots with --robot, or build your own with --robot custom and the
settings m, N, J and f (every joint of a custom mechanism allows f freedoms). The cast and the
formula come from robot_anatomy.py, the episode's code.
"""

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param
from robot_anatomy import ALSO, CAST, Mechanism, actuation, directions, dof, pushes

ROBOTS = {r.name: r for r in CAST + ALSO}


def run(robot, m, N, J, f, nonholonomic, motors):
    if robot == "custom":
        mech = Mechanism("custom", m, N, [f] * J, motors, nonholonomic=nonholonomic)
        if nonholonomic > max(dof(mech), 0):
            raise SystemExit(f"{nonholonomic} nonholonomic constraints are too many: each takes away one direction to move "
                             f"in, and this mechanism has {max(dof(mech), 0)}")
        mech.pushes = min(motors, max(directions(mech), 0))        # more motors than directions push in no new one
    else:
        mech = ROBOTS[robot]
    return {"mech": mech, "dof": dof(mech), "directions": directions(mech), "pushes": pushes(mech),
            "actuation": actuation(mech)}


def reading(res):
    if res["directions"] <= 0:
        return "it can't move"
    return res["actuation"] + (", and nonholonomic" if res["mech"].nonholonomic else "")


def report(res, p):
    r = res["mech"]
    N, J, fs = r.links, len(r.joints), sum(r.joints)
    print(f"{r.name}: moves in {'a plane' if r.m == 3 else 'space'} (m = {r.m}), N = {N} links counting "
          f"the ground, J = {J} joint{'s' * (J != 1)} allowing {fs} freedom{'s' * (fs != 1)} in all")
    print(f"dof = m (N - 1 - J) + sum f = {r.m} ({N} - 1 - {J}) + {fs} = {res['dof']}")
    if res["dof"] <= 0:
        print("dof <= 0: a structure that can't move (below 0, one with more constraints than it needs)")
        return
    n, free = res["pushes"], res["directions"]
    if r.nonholonomic:
        print(f"nonholonomic constraints: {r.nonholonomic}, such as wheels that can't slip sideways: at any instant it can "
              f"move in {res['dof']} - {r.nonholonomic} = {free} direction{'s' * (free != 1)}")
    if not free:
        print("no direction is left: it can't move")
        return
    print(f"motors: {r.motors}, pushing it in {n} of the {free} direction{'s' * (free != 1)} it can move in: {reading(res)}")


def plot(fig, res, p):
    rows = CAST + ALSO
    if p.robot == "custom":
        rows = rows + [res["mech"]]
    ax = fig.add_subplot()
    names = [r.name for r in rows]
    x = range(len(rows))
    ax.bar([i - 0.27 for i in x], [dof(r) for r in rows], 0.27, color=pl.STATE, label="degrees of freedom")
    ax.bar(x, [max(directions(r), 0) for r in rows], 0.27, color=pl.MEASURED, label="directions it can move in at any instant")
    ax.bar([i + 0.27 for i in x], [pushes(r) for r in rows], 0.27, color=pl.COMMAND,
           label="directions its motors push it in")
    chosen = names.index(res["mech"].name)
    ax.axvspan(chosen - 0.5, chosen + 0.5, color=pl.TARGET, alpha=0.12)
    ax.set_xticks(list(x), names, rotation=35, ha="right")
    ax.set_ylabel("count")
    hint = "" if p.robot == "custom" else "   (to build your own, choose custom)"
    ax.set_title(f"{res['mech'].name}: {res['dof']} degree{'' if res['dof'] == 1 else 's'} of freedom, {reading(res)}{hint}")
    ax.legend()


def verify(res, p):
    """The episode's table: the cast's degrees of freedom, the directions they can move in, and the reading."""
    assert [dof(r) for r in CAST] == [1, 2, 6, 2, 3, 6]
    assert [dof(r) for r in ALSO] == [3, 6, 36, 1]
    assert [directions(r) for r in CAST] == [1, 2, 6, 2, 2, 6]
    assert [actuation(r) for r in CAST] == ["fully actuated"] * 3 + ["underactuated", "fully actuated", "underactuated"]


EXPERIMENT = Experiment(
    "Degrees of freedom: Grubler's formula", run, report, plot, verify=verify, figsize=(10.0, 5.5),
    params=[
        Param("robot", "6-axis arm", choices=list(ROBOTS) + ["custom"], help="one of the cast, or custom"),
        Param("m", 3, choices=[3, 6], help="custom: 3 for a plane, 6 for space"),
        Param("N", 4, 1, 40, "", "custom: number of links, counting the ground"),
        Param("J", 4, 0, 40, "", "custom: number of joints"),
        Param("f", 1, 1, 3, "", "custom: freedoms each joint allows"),
        Param("nonholonomic", 0, 0, 5, "", "custom: constraints on its velocities alone, such as wheels that can't slip"),
        Param("motors", 1, 0, 40, "", "custom: number of motors"),
    ],
    tries=[
        ("--robot custom --m 3 --N 4 --J 4", "a four-bar linkage: 3 (4 - 1 - 4) + 4 = 1, so one motor drives it"),
        ("--robot custom --m 3 --N 3 --J 3", "a triangle of three bars: 3 (3 - 1 - 3) + 3 = 0, a structure"),
        ("--robot custom --m 6 --N 2 --J 1 --f 3", "a ball joint holding one link in space: 6 (2 - 1 - 1) + 3 = 3"),
        ("--robot rover", "3 degrees of freedom, but its wheels can't slip sideways: 2 directions to move in, and 2 motors "
         "push it in both, so it is fully actuated, and nonholonomic"),
        ("--robot custom --m 3 --N 2 --J 0 --motors 3", "three wheels that roll in every direction: no constraint, "
         "3 directions, 3 motors"),
        ("--robot octocopter", "eight rotors, but all of them push along its own up: 4 directions of its 6"),
        ("--robot humanoid", "36 degrees of freedom and 30 motors: the 6 of its torso, free in space, have no motor"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
