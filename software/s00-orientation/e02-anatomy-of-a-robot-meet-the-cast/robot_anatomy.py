#!/usr/bin/env python3
"""
Robotics from the Ground Up - Episode 0.2, "Anatomy of a Robot: Meet the Cast"
Companion code: count the degrees of freedom of the series' cast, and run a vacuum robot's
sense-think-act loop in a simulated room.

Part 1, degrees of freedom. Grubler's formula (Lynch & Park, Modern Robotics, 2017, section 2.2):

    dof = m (N - 1 - J) + (f_1 + f_2 + ... + f_J)

    m    3 for a mechanism that moves in a plane, 6 for one that moves in space (not a mass!)
    N    number of links, counting the ground as one link
    J    number of joints
    f_i  freedoms that joint i allows: 1 for a revolute joint (hinge), a prismatic joint (slider) or a helical
         joint (screw); 2 for a cylindrical or a universal joint; 3 for a spherical or a planar joint

    The same count in constraints: a joint that allows f_i freedoms imposes c_i = m - f_i constraints, and
    dof = m (N - 1) - (c_1 + ... + c_J). The formula assumes that the joints' constraints are independent;
    special geometry can break that.

    Nonholonomic constraints are counted apart. A rolling wheel can't slip sideways: that limits the robot's velocity
    at any instant, not where it can go, so it takes away no degree of freedom. It takes away a direction of motion:
    directions = dof - nonholonomic constraints.

    Actuation: a robot is fully actuated when its actuators can push it in every direction it can move in at that
    instant, and underactuated when they can't. That's not a count of motors: a multirotor's rotors all push along its
    own up, so however many it has, they push in 4 directions (a thrust and three turns) of its 6. The rover's two
    motors push it in both directions its wheels allow (forward and turning): fully actuated, and nonholonomic. Some
    books compare the actuators with the degrees of freedom instead, 2 against 3, and call it underactuated.

Part 2, a vacuum robot with no map ("bump and turn"):

    sense  a bumper (touching a wall or furniture) and four infrared cliff sensors (floor below, or a drop)
    think  drive straight; after a bump or a drop, back off for 0.5 s, then turn 60 to 180 degrees
           to the left or right, chosen at random, and drive straight again
    act    two drive wheels, commanded as a forward speed v [m/s] and a turning rate w [rad/s]

    The loop runs every dt = 0.05 s (20 ticks per second). A real robot sleeps until its next tick;
    the simulation does too with --realtime, and otherwise runs as fast as it can.

Every number in the episode comes from this file:

    python3 robot_anatomy.py cast                    # the cast: dof by Grubler's formula, motors, actuation
    python3 robot_anatomy.py vacuum                  # 10 simulated minutes: bumps, cliffs, coverage
    python3 robot_anatomy.py vacuum --no-cliff       # the cliff sensors are blind: watch it fall
    python3 robot_anatomy.py vacuum --no-cliff --start stairs   # the same, starting in front of the stairs
    python3 robot_anatomy.py vacuum --minutes 30            # the last few percent take the longest
    python3 robot_anatomy.py vacuum --layout wide --seed 7 --minutes 30   # the first sensor layout: a fall
    python3 robot_anatomy.py vacuum --layout wide --runs 40 --minutes 30  # how often: 5 falls in 40 runs
    python3 robot_anatomy.py vacuum --runs 200 --minutes 30               # the final layout: none in 200
    python3 robot_anatomy.py vacuum --realtime       # sleeps dt every tick, like the robot (10 real minutes)

Standard-library Python 3.8+ only.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass, field


# ====================================================================== part 1: degrees of freedom
@dataclass
class Mechanism:
    name: str
    m: int                   # 3: moves in a plane, 6: moves in space
    links: int               # N, counting the ground
    joints: list[int]        # f_i of every joint
    motors: int              # actuators that drive it (the gripper of an arm not counted)
    pushes: int | None = None  # independent directions its actuators push it in (None: one per motor)
    nonholonomic: int = 0    # constraints on its velocities alone, such as wheels that can't slip sideways


def dof(r: Mechanism) -> int:
    """Grubler's formula: dof = m (N - 1 - J) + sum of f_i."""
    N, J = r.links, len(r.joints)
    return r.m * (N - 1 - J) + sum(r.joints)


def directions(r: Mechanism) -> int:
    """In how many independent directions it can move at any instant: its dof, less its nonholonomic constraints."""
    return dof(r) - r.nonholonomic


def pushes(r: Mechanism) -> int:
    """In how many independent directions its actuators can push it (the rank of its input matrix)."""
    return r.motors if r.pushes is None else r.pushes


def actuation(r: Mechanism) -> str:
    """Fully actuated if its actuators can push it in every direction it can move in, underactuated if not."""
    if not r.motors:
        return "no motor"
    return "fully actuated" if pushes(r) >= directions(r) else "underactuated"


CAST = [  # the recurring robots of the series
    Mechanism("pendulum", 3, 2, [1], 1),                 # one link on a revolute joint, one motor
    Mechanism("2R arm", 3, 3, [1, 1], 2),                 # two links, two revolute joints, in a plane
    Mechanism("6-axis arm", 6, 7, [1] * 6, 6),            # six links in space, six revolute joints
    Mechanism("cart-pole", 3, 3, [1, 1], 1),              # cart on a prismatic joint, pole on a revolute one
    Mechanism("rover", 3, 2, [], 2, nonholonomic=1),      # one rigid body on the floor, two drive wheels
    Mechanism("quadrotor", 6, 2, [], 4),                  # one rigid body flying free, four rotors
]
ALSO = [  # the other robots of the episode
    Mechanism("vacuum robot", 3, 2, [], 2, nonholonomic=1),
    Mechanism("octocopter", 6, 2, [], 8, pushes=4),       # eight rotors, all pushing along its own up
    Mechanism("humanoid", 6, 32, [1] * 30, 30),           # a torso and 30 links on 30 motorized joints, free
    Mechanism("door", 3, 2, [1], 0),
]


def cast_table(rows: list[Mechanism]) -> str:
    """Grubler's four numbers and the dof; then the directions it can move in at any instant, and those it is pushed in."""
    out = [f"{'robot':14s}{'m':>3s}{'N':>4s}{'J':>4s}{'sum f':>7s}{'dof':>5s}{'nonholonomic':>14s}{'can move':>10s}"
           f"{'motors':>8s}{'pushed in':>11s}  actuation"]
    for r in rows:
        out.append(f"{r.name:14s}{r.m:3d}{r.links:4d}{len(r.joints):4d}{sum(r.joints):7d}{dof(r):5d}{r.nonholonomic:14d}"
                   f"{directions(r):10d}{r.motors:8d}{pushes(r):11d}  {actuation(r)}")
    return "\n".join(out)


# ====================================================================== part 2: the vacuum robot
# The room, in metres: floor from x = 0 to 5 and y = 0 to 4, with walls all around. In the corner at
# x > 3.8, y < 1.2 the floor ends at a stairwell: no wall there, just a drop. The sofa is furniture.
ROOM = (0.0, 0.0, 5.0, 4.0)
STAIRS = (3.8, 0.0, 5.0, 1.2)
SOFA = (1.2, 2.8, 2.4, 3.4)
DOCK = (0.35, 0.6, 0.0)                  # start pose: x, y [m], heading [rad], just off its dock
STAIRS_START = (2.9, 0.6, 0.0)           # another start: facing the stairs, 0.9 m from the edge
STARTS = {"dock": DOCK, "stairs": STAIRS_START}

R_BODY = 0.17                            # radius of the round body [m]
WHEEL_Y = 0.12                           # drive wheels sit 0.12 m left and right of the centre
# Four infrared cliff sensors under the front edge, 0.16 m from the centre: two at the front (20 degrees left and
# right of the heading) and one ahead of each wheel (60 degrees). They sit close enough together that no corner of a
# drop slips between them, and wide enough that no wheel reaches a drop they haven't seen (an earlier layout, at 35
# and 65 degrees, let a corner slip in between: the robot then fell while turning, now and then).
CLIFF = tuple((0.16, math.radians(a)) for a in (20, -20, 60, -60))  # (distance from centre [m], angle from heading)
CLIFF_WIDE = ((0.16, math.radians(35)), (0.16, math.radians(-35)), (0.155, math.radians(65)), (0.155, math.radians(-65)))
LAYOUTS = {"final": CLIFF, "wide": CLIFF_WIDE}  # wide: the first layout, which let a corner slip through
R_CLEAN = 0.15                           # brushes clean a 0.30 m wide track
V_CRUISE, V_BACK, W_TURN = 0.30, -0.10, 1.6   # m/s, m/s, rad/s
DT = 0.05                                # s: 20 ticks per second
BACK_TICKS = 10                          # back off for 0.5 s
CELL = 0.05                              # coverage grid [m]


def inside(p, rect) -> bool:
    return rect[0] <= p[0] <= rect[2] and rect[1] <= p[1] <= rect[3]


def touches(x, y, r, rect) -> bool:
    """Does the disc (x, y, r) overlap the rectangle?"""
    cx, cy = min(max(x, rect[0]), rect[2]), min(max(y, rect[1]), rect[3])
    return (x - cx) ** 2 + (y - cy) ** 2 < r * r


class World:
    """The room: what the robot's sensors would read, and what its wheels can do."""

    def blocked(self, x, y) -> bool:
        x0, y0, x1, y1 = ROOM
        return x - R_BODY < x0 or x + R_BODY > x1 or y - R_BODY < y0 or y + R_BODY > y1 or \
            touches(x, y, R_BODY, SOFA)

    def drop(self, p) -> bool:
        return inside(p, STAIRS)


@dataclass
class VacuumRobot:
    x: float
    y: float
    heading: float
    cliff_on: bool = True
    cliff: tuple = CLIFF                 # where the cliff sensors sit
    rng: random.Random = field(default_factory=lambda: random.Random(1))
    mode: str = "cruise"                 # cruise -> back -> turn -> cruise
    ticks: int = 0
    turn_left: float = 0.0
    bumped: bool = False                 # the bumper switch: set when the last move hit something

    def points(self, offsets):
        return [(self.x + d * math.cos(self.heading + a), self.y + d * math.sin(self.heading + a))
                for d, a in offsets] if offsets else []

    def wheels(self):
        return self.points(((WHEEL_Y, math.pi / 2), (WHEEL_Y, -math.pi / 2)))

    # ------------------------------------------------------------------ the loop
    def sense(self, world: World):
        """SENSE: the bumper, and the four cliff sensors (blind ones never see a drop)."""
        drop = self.cliff_on and any(world.drop(p) for p in self.points(self.cliff))
        return self.bumped, drop

    def think(self, bump: bool, drop: bool):
        """THINK: cruise; after a bump or a drop, back off for 0.5 s, then turn 60 to 180 degrees."""
        event = None
        if self.mode == "cruise" and (bump or drop):
            event = "bump" if bump else "cliff"
            self.mode, self.ticks = "back", BACK_TICKS
            self.turn_left = self.rng.choice((-1, 1)) * math.radians(self.rng.uniform(60, 180))
        if self.mode == "back":
            self.ticks -= 1
            if self.ticks == 0:
                self.mode = "turn"
            return V_BACK, 0.0, event
        if self.mode == "turn":
            step = math.copysign(min(abs(self.turn_left), W_TURN * DT), self.turn_left)
            self.turn_left -= step
            if abs(self.turn_left) < 1e-9:
                self.mode = "cruise"
            return 0.0, step / DT, event
        return V_CRUISE, 0.0, event

    def act(self, world: World, v: float, w: float, dt: float):
        """ACT: the wheels move the body (simulated); a move into a wall or the sofa is stopped by it."""
        nx = self.x + v * math.cos(self.heading) * dt
        ny = self.y + v * math.sin(self.heading) * dt
        self.heading = (self.heading + w * dt + math.pi) % (2 * math.pi) - math.pi
        self.bumped = world.blocked(nx, ny)
        if not self.bumped:
            self.x, self.y = nx, ny


def simulate(minutes: float = 10.0, seed: int = 1, cliff: bool = True, realtime: bool = False, layout: str = "final",
             start: tuple = DOCK):
    """Run the loop from the pose `start`. Returns a dict: poses [(t, x, y, heading, mode)], events [(t, kind)],
    fell_at (time of the fall, or None), coverage(t) as a list per minute, and first_covered
    {(i, j): tick} for every floor cell of the coverage grid."""
    world = World()
    robot = VacuumRobot(*start, cliff_on=cliff, cliff=LAYOUTS[layout], rng=random.Random(seed))
    nx, ny = round((ROOM[2] - ROOM[0]) / CELL), round((ROOM[3] - ROOM[1]) / CELL)
    floor = {(i, j) for i in range(nx) for j in range(ny)
             if not inside(((i + 0.5) * CELL, (j + 0.5) * CELL), STAIRS)
             and not inside(((i + 0.5) * CELL, (j + 0.5) * CELL), SOFA)}
    first: dict = {}
    poses, events, per_minute = [], [], []
    fell_at = None
    n_ticks = int(round(minutes * 60 / DT))
    for k in range(n_ticks):
        t = k * DT
        bump, drop = robot.sense(world)            # SENSE
        v, w, event = robot.think(bump, drop)      # THINK
        if event:
            events.append((round(t, 2), event))
        robot.act(world, v, w, DT)                 # ACT
        poses.append((round(t + DT, 3), robot.x, robot.y, robot.heading, robot.mode))
        i0, i1 = int((robot.x - R_CLEAN) / CELL), int((robot.x + R_CLEAN) / CELL)
        j0, j1 = int((robot.y - R_CLEAN) / CELL), int((robot.y + R_CLEAN) / CELL)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                if (i, j) in floor and (i, j) not in first and \
                        ((i + 0.5) * CELL - robot.x) ** 2 + ((j + 0.5) * CELL - robot.y) ** 2 <= R_CLEAN ** 2:
                    first[(i, j)] = k + 1
        if any(world.drop(p) for p in robot.wheels()):  # a wheel over the edge: it falls
            fell_at = round(t + DT, 2)
            events.append((fell_at, "fell"))
            break
        if (k + 1) % int(round(60 / DT)) == 0:
            per_minute.append(len(first) / len(floor))
        if realtime:
            time.sleep(DT)                         # a real robot waits for its next tick
    return {"poses": poses, "events": events, "fell_at": fell_at, "per_minute": per_minute,
            "coverage": len(first) / len(floor), "first_covered": first, "floor_cells": len(floor),
            "grid": (nx, ny), "minutes": minutes, "cliff": cliff, "seed": seed, "layout": layout, "start": start}


def report(res) -> str:
    ev = res["events"]
    lines = [f"vacuum robot, seed {res['seed']}, cliff sensors {'on' if res['cliff'] else 'BLIND'} "
             f"({res['layout']} layout), "
             f"{res['minutes']:g} simulated minutes at dt = {DT} s ({1 / DT:.0f} ticks per second)"]
    bumps = sum(1 for _, k in ev if k == "bump")
    cliffs = sum(1 for _, k in ev if k == "cliff")
    first_cliff = next((t for t, k in ev if k == "cliff"), None)
    lines.append(f"  bumps: {bumps}   cliffs seen: {cliffs}" +
                 (f"   (first drop seen at t = {first_cliff:.2f} s)" if first_cliff is not None else ""))
    if res["fell_at"] is not None:
        lines.append(f"  FELL DOWN THE STAIRS at t = {res['fell_at']:.2f} s")
    for m, c in enumerate(res["per_minute"], 1):
        if m in (1, 2, 5, 10, 20, 30, 60) or m == len(res["per_minute"]):
            lines.append(f"  floor cleaned after {m:2d} min: {100 * c:5.1f} %")
    lines.append(f"  floor cleaned at the end: {100 * res['coverage']:.1f} % of "
                 f"{res['floor_cells'] * CELL * CELL:.2f} m^2")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cast", help="degrees of freedom and motors of the cast")
    v = sub.add_parser("vacuum", help="simulate the vacuum robot")
    v.add_argument("--minutes", type=float, default=10.0)
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--no-cliff", action="store_true", help="blind cliff sensors (covered in dust)")
    v.add_argument("--realtime", action="store_true", help="sleep dt every tick, as the robot does")
    v.add_argument("--layout", choices=sorted(LAYOUTS), default="final",
                   help="cliff sensor layout: final (20 and 60 degrees) or wide (35 and 65, the first try)")
    v.add_argument("--runs", type=int, default=0, help="run seeds 1..RUNS and count the falls")
    v.add_argument("--start", choices=sorted(STARTS), default="dock",
                   help="where it starts: dock (just off its dock) or stairs (facing the stairs, 0.9 m away)")
    a = ap.parse_args()
    if a.cmd == "cast":
        print(cast_table(CAST))
        print()
        print(cast_table(ALSO))
    else:
        if a.runs:
            falls = [s for s in range(1, a.runs + 1)
                     if simulate(a.minutes, s, cliff=not a.no_cliff, layout=a.layout, start=STARTS[a.start])["fell_at"]
                     is not None]
            print(f"{a.layout} layout, {a.runs} runs of {a.minutes:g} min: fell in {len(falls)} "
                  f"(seeds {falls})")
        else:
            print(report(simulate(a.minutes, a.seed, cliff=not a.no_cliff, realtime=a.realtime, layout=a.layout,
                                  start=STARTS[a.start])))


if __name__ == "__main__":
    main()
