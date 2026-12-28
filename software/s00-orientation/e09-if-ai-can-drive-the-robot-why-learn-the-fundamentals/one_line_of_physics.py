"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
One line of physics moves a learned policy from one pendulum to another, with no new data.

A ball of mass m on a light rod of length L, turned by a motor too weak to lift it in one go. theta is measured from
hanging straight down, b is the friction of the joint, and the goal is to stand upright, theta = pi:

    m L^2 theta'' = -m g L sin(theta) - b theta' + tau,      |tau| <= tau_max

Divide by m g L, count the time in units of sqrt(L/g), and nothing is left of m, L and g:

    theta'' = -sin(theta) - beta theta' + u,      u = tau / (m g L),      beta = b / (m L^2 sqrt(g/L))

Pendulums with the same beta and the same largest u obey the same equation, so one policy serves them all. In units:

    pi_B(theta, omega) = (m_B L_B) / (m_A L_A) pi_A(theta, omega sqrt(L_B / L_A))

pi_A is a network with 17,153 numbers. It learned on pendulum A, from one hour of demonstrations (demonstrations.py), and
its numbers are in policy.npz.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

G = 9.81                                    # m/s^2
DT = 0.01                                   # s: the policy is asked 100 times a second
SPEED = 8.0                                 # rad/s: the fastest random start of pendulum A
SECONDS = 20.0                              # how long each test lasts
POLICY = Path(__file__).resolve().parent / "policy.npz"
SIZES = ((1.0, 0.5), (1.0, 0.6), (1.0, 0.7), (2.0, 1.0), (3.0, 2.0))      # kg, m


# ---------------------------------------------------------------- the robots
@dataclass(frozen=True)
class Pendulum:
    m: float                                # kg
    L: float                                # m
    b: float                                # N m s/rad
    tau_max: float                          # N m

    @property
    def weight(self):                       # the torque that holds it level [N m]
        return self.m * G * self.L

    @property
    def rate(self):                         # the unit of its speed, sqrt(g/L) [1/s]
        return np.sqrt(G / self.L)

    @property
    def beta(self):                         # its friction, without a unit
        return self.b / (self.m * self.L ** 2 * self.rate)

    @property
    def u_max(self):                        # its motor, without a unit
        return self.tau_max / self.weight


A = Pendulum(m=1.0, L=0.5, b=0.02, tau_max=2.0)       # the series' pendulum, where the network learned


def like_A(m, L, motor=1.0, friction=1.0):
    """Another pendulum with a motor and a friction as large for its size as A's, times motor and times friction."""
    return Pendulum(m, L, friction * A.b * (m / A.m) * (L / A.L) ** 1.5, motor * A.tau_max * (m * L) / (A.m * A.L))


def step(p, theta, omega, tau, dt=DT):
    """One step of the equation of motion, by fourth-order Runge-Kutta. Works on arrays: many pendulums at once."""
    def f(th, om):
        return om, (tau - p.b * om - p.weight * np.sin(th)) / (p.m * p.L ** 2)

    k1 = f(theta, omega)
    k2 = f(theta + dt / 2 * k1[0], omega + dt / 2 * k1[1])
    k3 = f(theta + dt / 2 * k2[0], omega + dt / 2 * k2[1])
    k4 = f(theta + dt * k3[0], omega + dt * k3[1])
    return (theta + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            omega + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))


def from_top(theta):
    """The angle from upright [rad], between -pi and pi."""
    return theta % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- the policies
def forward(W, theta, omega):
    """The network: sin, cos and speed in, two layers of 128 neurons, and the torque out, as a share of A's largest."""
    x = np.stack([np.sin(theta), np.cos(theta), omega / 5.0], axis=-1).astype(np.float32)
    h1 = np.tanh(x @ W[0] + W[1])
    h2 = np.tanh(h1 @ W[2] + W[3])
    return h1, h2, (h2 @ W[4] + W[5])[..., 0]


def load(file=POLICY):
    with np.load(file) as f:
        return [f[k] for k in f.files]


def network(theta, omega, W=load() if POLICY.exists() else None):
    """pi_A: angle [rad] and speed [rad/s] in, torque [N m] out."""
    return A.tau_max * forward(W, np.asarray(theta, float), np.asarray(omega, float))[2].astype(float)


def with_the_line(policy, B, speed=True, torque=True):
    """pi_B: the same policy, with its input and its output in B's units."""
    k_speed = np.sqrt(B.L / A.L) if speed else 1.0
    k_torque = (B.m * B.L) / (A.m * A.L) if torque else 1.0
    return lambda theta, omega: k_torque * policy(theta, omega * k_speed)


# ---------------------------------------------------------------- the test
def starts(p, n, seed):
    """n random starts: any angle, and a speed up to 8 rad/s for A, and as fast for its size for another pendulum."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, n), rng.uniform(-1.0, 1.0, n) * SPEED * p.rate / A.rate


def drive(p, policy, theta, omega, t_end=SECONDS):
    """The policy drives the pendulums from these starts: their angles and torques, one row per time step."""
    theta, omega = np.array(theta, float), np.array(omega, float)
    angles, torques = [theta], []
    for _ in range(int(round(t_end / DT))):
        tau = np.clip(policy(theta, omega), -p.tau_max, p.tau_max)
        theta, omega = step(p, theta, omega, tau)
        angles.append(theta)
        torques.append(tau)
    return np.array(angles), np.array(torques)


def stands(angles):
    """Which of them stand at the end: within 5 degrees of upright for the last two seconds."""
    return (np.abs(from_top(angles[-int(2.0 / DT):])) < np.radians(5.0)).all(axis=0)


@lru_cache(maxsize=64)                      # what has been counted once needs no second time
def score(p, policy, n=400, seed=0):
    """How many of n random starts the policy brings up and keeps up."""
    return int(stands(drive(p, policy, *starts(p, n, seed))[0]).sum())


# ---------------------------------------------------------------- the experiment
@lru_cache(maxsize=16)                      # a slider that comes back finds its result again
def run(m, L, motor, friction, n, seed):
    B = like_A(m, L, motor, friction)
    begin = np.array([1e-3]), np.zeros(1)   # hanging still
    out = {"B": B, "A": score(A, network, n, seed)}
    for name, policy in (("as trained", network), ("with the line", with_the_line(network, B))):
        out[name] = score(B, policy, n, seed)
        out[name, "angle"], out[name, "torque"] = drive(B, policy, *begin)
    out["A", "angle"], _ = drive(A, network, *begin)
    return out


def report(r, p):
    B = r["B"]
    print(f"pendulum A   {A.m:g} kg, {A.L:g} m, motor {A.tau_max:.3g} N m, {100 * A.u_max:.0f}% of what holds it level")
    print(f"             with the network, after {SECONDS:g} s it is standing in {r['A']} of {p.n} random starts")
    print(f"pendulum B   {B.m:g} kg, {B.L:g} m, motor {B.tau_max:.3g} N m, {100 * B.u_max:.0f}% of what holds it level")
    print(f"             the same network, as trained:   {r['as trained']:3d} of {p.n}")
    print(f"             with the line of physics:       {r['with the line']:3d} of {p.n}")
    print(f"the line     speed x {np.sqrt(B.L / A.L):.3f} before the network, torque x {B.m * B.L / (A.m * A.L):.4g} after it")
    print(f"no units     friction beta: A {A.beta:.4f}, B {B.beta:.4f};  largest u: A {A.u_max:.3f}, B {B.u_max:.3f}")


def plot(fig, r, p):
    t = np.arange(len(r["A", "angle"])) * DT
    B = r["B"]
    for k, (title, unit) in enumerate((("In seconds", (1.0, 1.0)), ("In units of sqrt(L/g)", (A.rate, B.rate)))):
        ax = fig.add_subplot(1, 2, k + 1)
        ax.axhline(180.0, color=pl.TARGET, ls="--", lw=1, label="upright")
        ax.axhline(-180.0, color=pl.TARGET, ls="--", lw=1)
        ax.plot(t * unit[1], np.degrees(r["as trained", "angle"][:, 0]), color=pl.MODEL, lw=1.2, label="B, the network as trained")
        ax.plot(t * unit[1], np.degrees(r["with the line", "angle"][:, 0]), color=pl.COMMAND, lw=3.2, label="B, with the line")
        ax.plot(t * unit[0], np.degrees(r["A", "angle"][:, 0]), color=pl.STATE, lw=1.6, label="A")
        ax.set_xlim(0.0, 8.0 if k == 0 else 25.0)
        ax.set_ylim(-400.0, 400.0)
        ax.set_xlabel("time [s]" if k == 0 else "time, without a unit")
        ax.set_ylabel("angle [deg]")
        ax.set_title(title, fontsize=10)
    fig.axes[1].legend(fontsize=8, loc="lower right")


def verify(r, p):
    """The numbers of the video, the other sizes of its table, and that both halves of the line are needed."""
    assert (r["A"], r["as trained"], r["with the line"]) == (400, 0, 400), (r["A"], r["as trained"], r["with the line"])
    assert sum(w.size for w in load()) == 17153
    B = r["B"]
    assert abs(B.beta - A.beta) < 1e-12 and abs(B.u_max - A.u_max) < 1e-12
    for m, L in SIZES[1:]:
        other = like_A(m, L)
        assert score(other, with_the_line(network, other)) == 400, (m, L)
    assert score(like_A(3.0, 2.0), network) == 0
    assert score(B, with_the_line(network, B, speed=False)) < 100 and score(B, with_the_line(network, B, torque=False)) == 0
    a, b = r["A", "angle"][:, 0], r["with the line", "angle"][:, 0]      # the same motion, sqrt(2) times slower
    late = np.interp(np.arange(400) * DT * np.sqrt(2.0), np.arange(len(b)) * DT, b)
    assert np.abs(np.degrees(late - a[:400])).max() < 12.0, np.abs(np.degrees(late - a[:400])).max()


EXPERIMENT = Experiment(
    "One line of physics", run, report, plot, verify=verify, figsize=(11.0, 4.8),
    params=[
        Param("m", 2.0, 0.1, 10.0, "kg", "mass of pendulum B"),
        Param("L", 1.0, 0.1, 5.0, "m", "length of pendulum B"),
        Param("motor", 1.0, 0.1, 2.0, "", "B's motor, for its size, as a multiple of A's"),
        Param("friction", 1.0, 0.0, 25.0, "", "B's friction, for its size, as a multiple of A's"),
        Param("n", 400, 1, 1000, "", "random starts"),
        Param("seed", 0, 0, 99, "", "which random starts"),
    ],
    tries=[
        ("--m 1 --L 0.6", "ten centimeters longer: the network manages without the line"),
        ("--m 1 --L 0.7", "twenty: on its own it fails two times out of three"),
        ("--m 3 --L 2", "four times as long: never without the line, always with it"),
        ("--motor 0.7", "a motor that is weaker for its load: no longer the same robot, and the line still works"),
        ("--friction 20", "twenty times the friction: the two robots are no longer the same, and the line can't help"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
