"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
Where the line of physics stops working, and what is needed beyond it.

Without units, a pendulum with a motor is two numbers: its friction beta, and the largest torque u of its motor
(one_line_of_physics.py). Every robot is a point on this map. Robots at the same point share one policy, exactly.
Robots at other points don't, and the map shows two different troubles:

    the network fails, but another policy could do it      collect new data there, or work out a new policy
    no policy can do it                                    the motor is too weak: change the robot

The border of the second region comes from the equation alone. The best that any motor can do for the height of the swing is to
push as hard as it can along the motion, all the time. If even that does not reach the top, nothing does.
"""

from functools import lru_cache

import numpy as np

from one_line_of_physics import A, DT, SECONDS, SPEED, from_top, like_A, network, starts, with_the_line
from one_line_of_physics import step as step_with_units
from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def step(theta, q, u, beta, h):
    """theta'' = -sin(theta) - beta theta' + u, one Runge-Kutta step of the length h, in units of sqrt(L/g)."""
    f = lambda th, v: -np.sin(th) - beta * v + u
    a1 = f(theta, q)
    a2 = f(theta + h / 2 * q, q + h / 2 * a1)
    a3 = f(theta + h / 2 * (q + h / 2 * a1), q + h / 2 * a2)
    a4 = f(theta + h * (q + h / 2 * a2), q + h * a3)
    return theta + h * q + h * h / 6 * (a1 + a2 + a3), q + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)


def share(beta, u_max, n=48, seed=3, t_end=60.0):
    """The share of n random starts that the network brings up and keeps up, for arrays of beta and u_max."""
    rng = np.random.default_rng(seed)
    b, u = (np.repeat(np.ravel(x), n).astype(np.float32) for x in (beta, u_max))
    theta = np.tile(rng.uniform(-np.pi, np.pi, n), np.size(beta)).astype(np.float32)
    q = np.tile(rng.uniform(-1, 1, n) * SPEED / A.rate, np.size(beta)).astype(np.float32)
    h, good = np.float32(DT * A.rate), np.ones(len(b), bool)
    steps, last = int(t_end / h), int(2.0 / DT)
    for k in range(steps):
        torque = np.clip(network(theta, q * np.float32(A.rate)).astype(np.float32) / np.float32(A.weight), -u, u)
        theta, q = step(theta, q, torque, b, h)
        if k >= steps - last:
            good &= np.abs(from_top(theta)) < np.radians(5.0)
    return good.reshape(np.shape(beta) + (n,)).mean(axis=-1)


def patient_test(p, policy, n=400, seed=0):
    """How many of n random starts stand after 20 s, after 40 s and so on, until no more of them get up: a weak motor needs many
    swings, and so more time."""
    theta, omega = starts(p, n, seed)
    counts, ticks = [], round(SECONDS / DT)
    while not counts or counts[-1] < n and (len(counts) == 1 or counts[-1] > counts[-2]):
        up = np.ones(n, bool)                                             # within 5 degrees of upright for the last two seconds
        for k in range(ticks):
            theta, omega = step_with_units(p, theta, omega, np.clip(policy(theta, omega), -p.tau_max, p.tau_max))
            if k >= ticks - round(2.0 / DT):
                up &= np.abs(from_top(theta)) < np.radians(5.0)
        counts.append(int(up.sum()))
    return counts


def next_swing(height, u, beta, h=0.01):
    """How high the ball gets when it starts at rest at the angle -height and the torque u pushes it along its motion."""
    theta, q, moving = -height, np.zeros(height.shape), np.ones(height.shape, bool)
    for _ in range(int(60.0 / h)):
        th, v = step(theta, q, u, beta, h)
        theta, q = np.where(moving, th, theta), np.where(moving, v, q)
        moving &= (q > 0) & (theta < np.pi)
        if not moving.any():
            break
    return theta


def weakest_motor(beta):
    """The smallest u that can still bring the ball up, for each beta. On the way to the top every swing has to get higher
    than the one before. So bisection finds, for many heights, the u that only just keeps a swing at its height, and the
    height that asks for the most decides. A motor a little stronger than that may need hundreds of swings."""
    height = np.linspace(0.05, 0.99, 60)[:, None] * np.pi * np.ones(len(beta))
    low, high = np.zeros(height.shape), np.ones(height.shape)
    for _ in range(14):
        middle = (low + high) / 2
        higher = next_swing(height, middle, beta) > height
        low, high = np.where(higher, low, middle), np.where(higher, middle, high)
    return high.max(axis=0)


@lru_cache(maxsize=8)
def the_map(cells):
    """What lies behind every robot: how often the network succeeds, and the weakest motors. It's the same for all robots, so it's
    worked out once, for the first figure, and then a robot moves over it at once."""
    print(f"the map      {cells} x {cells} robots, 48 random starts for each: this takes a while, but only once", flush=True)
    beta, u, line = np.linspace(0.0, 0.4, cells), np.linspace(0.02, 0.8, cells), np.linspace(0.0, 0.4, 25)
    return {"beta": beta, "u": u, "share": share(*np.meshgrid(beta, u)), "line": (line, weakest_motor(line))}


@lru_cache(maxsize=32)                                                    # a slider that comes back finds its result again
def run(friction, motor):
    robot = like_A(2.0, 1.0, motor=motor, friction=friction)               # as big as pendulum B
    here, counts = (np.array([robot.beta]), np.array([robot.u_max])), patient_test(robot, with_the_line(network, robot))
    return {"here": here, "score": counts[0], "counts": counts, "limit": float(weakest_motor(here[0])[0])}


def report(r, p):
    beta, u = float(r["here"][0][0]), float(r["here"][1][0])
    most = max(r["counts"])
    later = f", after {SECONDS * (r['counts'].index(most) + 1):g} s in {most}" if most > r["score"] else ""
    print(f"this robot   {p.friction:.1f} times A's friction: beta {beta:.3f};  {p.motor:.2f} times A's motor: u {u:.3f}")
    print(f"the network  with the line, after {SECONDS:g} s the ball is standing in {r['score']} of 400 random starts{later}")
    print("the limit    " + (f"with this friction, no motor weaker than u = {r['limit']:.3f} can bring the ball up from the bottom"
                              if beta else "without friction there is none: any motor can bring the ball up, swing by swing"))
    verdict = ("the network can drive it" if r["score"] > 396 else "the network can drive it, it only needs more time" if most > 396
               else "a better policy could: collect new data" if u > r["limit"] else "no policy can: it needs a stronger motor")
    print(f"so           {verdict}")


def plot(fig, r, p):
    behind = the_map(p.cells)
    ax = fig.add_subplot()
    image = ax.pcolormesh(behind["beta"], behind["u"], 100 * behind["share"], cmap="Greens", vmin=0, vmax=100, shading="nearest")
    fig.colorbar(image, ax=ax, label="random starts that stand after 60 sqrt(L/g) [%]")
    ax.plot(*behind["line"], color=pl.TARGET, lw=2.5, label="below this line, no policy can do it")
    ax.plot([A.beta], [A.u_max], "o", color=pl.STATE, ms=8, mec="w", label="A, and every robot like it")
    ax.plot(*r["here"], "s", color=pl.COMMAND, ms=8, mec="w", label="this robot")
    ax.set_xlabel("friction, without a unit: beta = b / (m L^2 sqrt(g/L))")
    ax.set_ylabel("largest torque, without a unit: u = tau_max / (m g L)")
    ax.set_ylim(0.0, 0.81)
    ax.legend(fontsize=8, loc="lower right")


def verify(r, p):
    """The numbers of the video: with twenty times the friction the motor is too weak for any policy."""
    assert float(r["here"][1][0]) < r["limit"] and r["score"] == 53, (r["here"], r["limit"], r["score"])
    assert abs(float(weakest_motor(np.array([0.018]))[0]) - 0.0245) < 3e-4
    assert share(np.array([A.beta]), np.array([A.u_max]))[0] == 1.0


EXPERIMENT = Experiment(
    "Where the line stops", run, report, plot, verify=verify, figsize=(8.6, 5.4),
    params=[
        Param("friction", 20.0, 0.0, 22.0, "", "this robot's friction, for its size, as a multiple of A's"),
        Param("motor", 1.0, 0.05, 1.9, "", "its motor, for its size, as a multiple of A's"),
        Param("cells", 21, help="cells of the map along each side; the video's map has 44"),
    ],
    tries=[
        ("--friction 1 --motor 0.1", "a very weak motor, but little friction: it only needs more swings, and so more time"),
        ("--friction 20 --motor 1.9", "a stronger motor for the same friction: now a better policy could do it, so new data is worth the work"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
