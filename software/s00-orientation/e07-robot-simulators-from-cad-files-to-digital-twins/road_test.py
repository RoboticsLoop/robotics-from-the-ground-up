"""Robotics from the Ground Up - Episode 0.7, "Robot Simulators: From CAD Files to Digital Twins"
Two files make a road test: files/bend.xodr is the road, and files/cut_in.xosc says who drives where, and when.

This reads both and plays them, without CARLA. The road's middle line comes from its curvature k(s):

    heading' = k(s),  x' = cos(heading),  y' = sin(heading)   a line: k = 0; an arc: k constant; a spiral: k linear in s

and lane -1 lies half a lane to the right of it. The other car changes from lane -2 to lane -1 once we are close. Our
car's controller sees it when half of it is over the marking, and then brakes to keep a gap of d_0 + T_gap v:

    a = K_d (gap - d_0 - T_gap v) + K_v (v_other - v),   between -8 and 2 m/s^2

The test passes if the gap between the bumpers never falls below 5 m.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

HERE = Path(__file__).resolve().parent / "files"
CAR = 4.5, 1.8  # length and width [m]
D_0, K_D, K_V = 4.0, 0.4, 0.9


def read_road(file=HERE / "bend.xodr", ds=0.05):
    """Arc length, place and heading of the reference line, the lanes' widths, and what the file says of each part."""
    road = ET.parse(file).getroot().find("road")
    s, x, y, h, starts = [0.0], [0.0], [0.0], [0.0], []
    for g in road.find("planView"):
        length, part = float(g.get("length")), g[0]
        k0 = float(part.get("curvStart", part.get("curvature", 0)))
        k1 = float(part.get("curvEnd", part.get("curvature", 0)))
        starts.append((part.tag, float(g.get("x")), float(g.get("y")), float(g.get("hdg")), x[-1], y[-1], h[-1]))
        n = int(round(length / ds))
        for i in range(n):
            a, b = (k0 + (k1 - k0) * j / n for j in (i, i + 1))
            mid = h[-1] + ds * (3 * a + b) / 8                    # the heading half a step on
            h.append(h[-1] + ds * (a + b) / 2)
            x.append(x[-1] + ds * np.cos(mid))
            y.append(y[-1] + ds * np.sin(mid))
            s.append(s[-1] + ds)
    lanes = {int(e.get("id")): float(w.get("a")) for e in road.iter("lane") if (w := e.find("width")) is not None}
    return {"s": np.array(s), "x": np.array(x), "y": np.array(y), "h": np.array(h), "lanes": lanes, "starts": starts,
            "length": float(road.get("length"))}


def read_scenario(file=HERE / "cut_in.xosc"):
    root, cars = ET.parse(file).getroot(), {}
    for who in root.find("Storyboard/Init/Actions"):
        at = who.find(".//LanePosition")
        cars[who.get("entityRef")] = {"s": float(at.get("s")), "lane": int(at.get("laneId")),
                                      "v": float(who.find(".//AbsoluteTargetSpeed").get("value"))}
    change = root.find(".//LaneChangeActionDynamics")
    return {"cars": cars, "takes": float(change.get("value")),
            "to": int(root.find(".//AbsoluteTargetLane").get("value")),
            "close": float(root.find(".//RelativeDistanceCondition").get("value")),
            "road": root.find(".//LogicFile").get("filepath")}


def middle(lanes, lane):
    """How far the middle of a lane lies from the reference line (to the left is positive)."""
    inner = sum(lanes[k] for k in lanes if 0 < k * np.sign(lane) < abs(lane))
    return np.sign(lane) * (inner + lanes[lane] / 2)


def run(brakes, T_gap, close, v_ours, t_end, dt=0.01):
    road, q = read_road(), read_scenario()
    ours, other = q["cars"]["ours"], q["cars"]["other"]
    s1, v1, s2, v2 = ours["s"], v_ours, other["s"], other["v"]
    d_from, d_to = middle(road["lanes"], other["lane"]), middle(road["lanes"], q["to"])
    began, out = None, []
    for k in range(int(round(t_end / dt)) + 1):
        t = k * dt
        if began is None and s2 - s1 < close:
            began = t
        share = 0.0 if began is None else min(1.0, (t - began) / q["takes"])
        d2 = d_from + (d_to - d_from) * (1 - np.cos(np.pi * share)) / 2          # "sinusoidal"
        gap, seen = s2 - s1 - CAR[0], share >= 0.5
        a = np.clip(K_D * (gap - D_0 - T_gap * v1) + K_V * (v2 - v1), -8, 2) if seen and brakes else 0.0
        out.append((t, s1, v1, s2, d2, gap, a, seen))
        if seen and gap <= 0:
            break                                                                # they touch, or we have passed it
        s1, v1, s2 = s1 + v1 * dt + a * dt * dt / 2, max(0.0, v1 + a * dt), s2 + v2 * dt
    return {"road": road, "scenario": q, "z": np.array(out, float), "began": began}


def report(r, p):
    z, road = r["z"], r["road"]
    print(f"the road: {road['length']:g} m, made of " + ", ".join(e[0] for e in road["starts"])
          + f"; lanes {sorted(road['lanes'])}")
    if r["began"] is None:
        print("the other car never came close enough to change lanes")
        return
    print(f"the other car starts to change lanes at {r['began']:.1f} s")
    seen = z[z[:, 7] > 0]
    if not len(seen):
        print("the simulated time ends before half of it is in our lane")
        return
    t, gap = seen[0, 0], seen[0, 5]
    if gap <= -2 * CAR[0]:
        print(f"half of it is in our lane at {t:.1f} s, and by then we have passed it: it ends up behind us")
        return
    if gap <= 0:
        print(f"half of it is in our lane at {t:.1f} s, and we are beside it: a crash, FAIL")
        return
    print(f"half of it is in our lane at {t:.1f} s, {gap:.1f} m ahead of us")
    if seen[-1, 5] <= 0:
        print(f"no gap is left at {seen[-1, 0]:.1f} s: a crash, FAIL")
        return
    k = int(seen[:, 5].argmin())
    print(f"smallest gap {seen[k, 5]:.1f} m at {seen[k, 0]:.1f} s, "
          f"hardest braking {max(0.0, -seen[:, 6].min()):.1f} m/s^2: " + ("PASS" if seen[k, 5] >= 5 else "FAIL"))


def plot(fig, r, p):
    a1, a2 = fig.subplots(1, 2, width_ratios=(1.5, 1))
    road, z = r["road"], r["z"]
    n = np.stack([-np.sin(road["h"]), np.cos(road["h"])])
    for d, ls in ((3.5, "-"), (0, "-"), (-3.5, "--"), (-7, "-")):
        a1.plot(road["x"] + d * n[0], road["y"] + d * n[1], color=pl.MODEL, ls=ls, lw=1)
    pl.equal(a1)
    a1.set_xlabel("x [m]")
    a1.set_ylabel("y [m]")
    a2.plot(z[:, 0], z[:, 5], color=pl.STATE, label="gap [m]")
    a2.plot(z[:, 0], z[:, 2], color=pl.COMMAND, label="our speed [m/s]")
    a2.axhline(5, color=pl.TARGET, ls="--", label="5 m")
    a2.set_xlabel("time [s]")
    a2.legend()


def verify(r, p):
    for _, x, y, h, x_, y_, h_ in r["road"]["starts"]:  # each part of the road starts where the last one ended
        assert np.hypot(x - x_, y - y_) < 0.01 and abs(h - h_) < 1e-6
    assert abs(r["road"]["s"][-1] - r["road"]["length"]) < 1e-6 and r["scenario"]["road"] == "bend.xodr"
    seen = r["z"][r["z"][:, 7] > 0]
    assert 5 <= seen[:, 5].min() < 9
    # by hand: 38 m apart, closing at 6 m/s: at 26 m after 2 s; 1.5 s later half of the car is over the line
    assert abs(r["began"] - 2.0) < 0.02 and abs(seen[0, 0] - 3.5) < 0.02
    assert abs(seen[0, 5] - (38 - 6 * 3.5 - 4.5)) < 0.15


EXPERIMENT = Experiment(
    "A car cuts in", run, report, plot, verify=verify, figsize=(11.0, 4.4),
    params=[
        Param("brakes", True, help="our car brakes for the other one"),
        Param("T_gap", 0.6, 0.2, 2.5, "s", "the time that our car keeps to the one ahead"),
        Param("close", 26.0, 10.0, 37.0, "m", "the other car changes lanes when we are this close"),
        Param("v_ours", 20.0, 12.0, 30.0, "m/s", "our speed"),
        Param("t_end", 10.0, 6.0, 12.0, "s", "simulated time"),
    ],
    tries=[
        ("--close 18", "a later cut: less room, and the test fails"),
        ("--v_ours 24", "faster by 4 m/s: the same controller fails"),
        ("--no-brakes", "a controller that doesn't look ahead: a crash"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
