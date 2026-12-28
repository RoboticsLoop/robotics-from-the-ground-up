"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
Why does it fail? One log of the robot and its equation of motion point at the part that is broken.

The robot is pendulum A with its network, and one part is not as it should be:

    motor     the share of the commanded torque that the motor really gives
    offset    how far the angle sensor is turned from its true zero

The network can only drop the ball. The equation says which torque the logged motion needs:

    tau_needed = m L^2 theta'' + b theta' + m g L sin(theta)

If the robot is as the equation says, tau_needed is the commanded torque: the points lie on a line with slope 1. A weak
motor makes the line less steep. A turned sensor leaves another trace: the difference follows cos(theta),
m g L offset cos(theta). A least squares fit of both at once tells them apart:

    tau_needed = (motor) tau + (offset) m g L cos(theta)

That is exact for a small offset only. So the fit is repeated with the corrected angle until nothing is left to correct.

The log holds the angle, with the noise of its sensor, and the commanded torque, 100 times a second. Speeds and accelerations
are fitted to it, a parabola over seven readings.
"""

from functools import lru_cache

import numpy as np
from scipy.signal import savgol_filter

from one_line_of_physics import A, DT, drive, from_top, network, score, stands, starts, step
from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


@lru_cache(maxsize=16)                                                    # another log of the same robot needs no new drive
def faulty(motor, offset, t_end=20.0, n=400, seed=0):
    """The robots with the fault, from n random starts: true angles, and the torques that the network commands."""
    theta, omega = starts(A, n, seed)
    angles, commands = [theta], []
    for _ in range(int(round(t_end / DT))):
        tau = np.clip(network(theta + offset, omega), -A.tau_max, A.tau_max)
        theta, omega = step(A, theta, omega, motor * tau)
        angles.append(theta)
        commands.append(tau)
    return np.array(angles), np.array(commands)


def needed(theta):
    """The torque that the equation asks for, from a logged angle: a parabola through every seven readings."""
    speed = savgol_filter(theta, 7, 2, deriv=1, delta=DT)
    acceleration = savgol_filter(theta, 7, 2, deriv=2, delta=DT)
    return A.m * A.L ** 2 * acceleration + A.b * speed + A.weight * np.sin(theta)


def run(motor, offset, noise, seconds, seed):
    angles, commands = faulty(motor, np.radians(offset))
    log, tau = angles[: int(seconds / DT), 0] + np.radians(offset), commands[: int(seconds / DT), 0]
    log = log + np.radians(noise) * np.random.default_rng(seed).normal(size=len(log))
    # a reading at the time k feels the torque of the steps before and after it: the mean of both
    mean = np.concatenate([[tau[0]], (tau[1:] + tau[:-1]) / 2])
    keep = slice(6, -6)
    off = 0.0
    for _ in range(6):                                                    # each time with the angle corrected a little better
        columns = np.stack([mean, A.weight * np.cos(log - off)], axis=1)[keep]
        (share, more), *_ = np.linalg.lstsq(columns, needed(log - off)[keep], rcond=None)
        off += more
    return {"log": log, "tau": mean[keep], "needed": needed(log)[keep], "fit": np.array([share, off]), "stand": int(stands(angles).sum())}


def report(r, p):
    print(f"the test     the ball stands at the end in {r['stand']} of 400 random starts")
    print(f"one log      {p.seconds:g} s, {len(r['log'])} readings of the angle and of the commanded torque")
    print(f"the fit      the motor gives {100 * r['fit'][0]:.0f}% of the torque, "
          f"the angle sensor is off by {round(np.degrees(r['fit'][1]), 1) + 0.0:+.1f} deg")
    print(f"the truth    the motor gives {100 * p.motor:.0f}% of the torque, the angle sensor is off by {p.offset:+.1f} deg")


def plot(fig, r, p):
    left, right = fig.subplots(1, 2)
    left.axline((0, 0), slope=1, color=pl.MODEL, lw=1.2, label="a healthy robot")
    left.plot(r["tau"], r["needed"], ".", ms=2.5, color=pl.MEASURED, label="the log")
    left.axline((0, 0), slope=r["fit"][0], color=pl.COMMAND, lw=1.6, label=f"the fit: {r['fit'][0]:.2f}")
    left.set_xlabel("commanded torque [N m]")
    left.set_ylabel("torque that the motion needed [N m]")
    left.legend(fontsize=8)
    angle, off = np.linspace(-180, 180, 181), np.degrees(r["fit"][1])
    right.plot(np.degrees(from_top(r["log"][6:-6] + np.pi)), r["needed"] - r["fit"][0] * r["tau"], ".", ms=2.5, color=pl.MEASURED)
    right.plot(angle, A.weight * (np.sin(np.radians(angle)) - np.sin(np.radians(angle - off))), color=pl.COMMAND, lw=1.6)
    right.set_xlabel("logged angle [deg]")
    right.set_ylabel("what the motor doesn't explain [N m]")


def verify(r, p):
    """The numbers of the video: 40% of the torque, and no ball stands; and a sensor turned by 5 degrees."""
    assert r["stand"] == 0 and abs(r["fit"][0] - 0.40) < 0.01 and abs(np.degrees(r["fit"][1])) < 0.3, r["fit"]
    q = run(1.0, 5.0, p.noise, p.seconds, p.seed)
    assert q["stand"] == 0 and abs(q["fit"][0] - 1.0) < 0.02 and abs(np.degrees(q["fit"][1]) - 5.0) < 0.3, (q["stand"], q["fit"])
    healthy = run(1.0, 0.0, p.noise, p.seconds, p.seed)
    assert healthy["stand"] == score(A, network) == 400 and abs(healthy["fit"][0] - 1.0) < 0.02


EXPERIMENT = Experiment(
    "Find the fault", run, report, plot, verify=verify, figsize=(11.0, 4.8),
    params=[
        Param("motor", 0.4, 0.05, 1.2, "", "the share of the commanded torque that the motor gives"),
        Param("offset", 0.0, -20.0, 20.0, "deg", "how far the angle sensor is turned"),
        Param("noise", 0.005, 0.0, 0.2, "deg", "noise of the angle sensor (standard deviation); 0.005 is one step of 16 bits"),
        Param("seconds", 10.0, 2.0, 20.0, "s", "length of the log"),
        Param("seed", 0, 0, 99, "", "which noise"),
    ],
    tries=[
        ("--motor 1 --offset 10", "the motor is fine, but the angle sensor is turned: the same failure, another cause"),
        ("--motor 1", "nothing is broken: the fit says so, too"),
        ("--noise 0.1", "twenty times the noise: the log looks useless, and the fit still finds the fault"),
        ("--seconds 3", "three seconds of log are enough"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
