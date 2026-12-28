"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
Where the network comes from: one hour of demonstrations, and what they have to show.

A teacher that knows the physics drives pendulum A. Far from the top it pumps energy into the swing, and near the top it
holds the ball:

    E = theta'^2 / (2 g / L) - cos(theta),   tau = tau_max clip(5 (1 - E)) sign(theta')     until E = 1, the energy of the top
    tau = -2 m g L (phi + phi' sqrt(L/g)),   phi = theta - pi                               near the top

360 demonstrations of 10 s, asked 100 times a second, are one hour and 360,000 examples: this angle, this speed, that torque.
The network is trained to give the teacher's torque (behavior cloning, Episode 15.1). It never sees an equation.

Every two seconds, someone gives the ball a push. Without the pushes the teacher never makes a mistake, so the network
never sees how to correct one, and it drops the ball every time.
"""

import math
from functools import lru_cache

import numpy as np

from one_line_of_physics import A, DT, POLICY, drive, forward, from_top, score, stands, starts, step
from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def teacher(theta, omega, p=A):
    phi, w = from_top(theta), omega / p.rate                              # angle from the top; speed without a unit
    energy = w ** 2 / 2 - np.cos(theta)
    pump = p.tau_max * np.clip(5.0 * (1.0 - energy), -1.0, 1.0) * np.where(w >= 0, 1.0, -1.0)
    hold = -2.0 * p.weight * (phi + w)
    near = (np.abs(phi + w) < 0.3) & (np.abs(phi) < 0.6)
    return np.clip(np.where(near, hold, pump), -p.tau_max, p.tau_max)


def demonstrate(hours, push, seed, seconds=10.0, every=2.0):
    """The teacher at work: angles, speeds and torques, (steps, demonstrations). push: the largest kick [rad/s]."""
    rng = np.random.default_rng(seed)
    n, steps, period = max(1, round(3600 * hours / seconds)), round(seconds / DT), round(every / DT)
    theta, omega = starts(A, n, seed)
    first = rng.integers(0, period, n)
    out = np.empty((3, steps, n))
    for k in range(steps):
        omega = omega + ((k + first) % period == 0) * rng.uniform(-push, push, n)
        out[:, k] = theta, omega, teacher(theta, omega)
        theta, omega = step(A, theta, omega, out[2, k])
    return out


def train(theta, omega, tau, epochs=6, batch=1000, rate=2e-3, seed=0, watch=None):
    """Fits the network to the examples: mean squared error, by Adam with a step that shrinks to zero. watch(k, W) looks on."""
    rng = np.random.default_rng(seed)
    x = np.stack([np.sin(theta), np.cos(theta), omega / 5.0], axis=-1).astype(np.float32)
    y = (tau / A.tau_max).astype(np.float32)
    W = []
    for n_in, n_out in ((3, 128), (128, 128), (128, 1)):
        W += [rng.normal(0.0, n_in ** -0.5, (n_in, n_out)).astype(np.float32), np.zeros(n_out, np.float32)]
    M, V = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W]
    total, k, losses = epochs * (len(y) // batch), 0, []
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for i in range(0, len(y) - batch + 1, batch):
            if watch:
                watch(k, W)
            pick = order[i:i + batch]
            a = x[pick]
            h1 = np.tanh(a @ W[0] + W[1])
            h2 = np.tanh(h1 @ W[2] + W[3])
            error = (h2 @ W[4] + W[5])[:, 0] - y[pick]
            losses.append(float(np.mean(error ** 2)))
            d3 = (2.0 * error / batch)[:, None]                            # the errors, backwards through the layers
            d2 = (d3 @ W[4].T) * (1.0 - h2 ** 2)
            d1 = (d2 @ W[2].T) * (1.0 - h1 ** 2)
            k += 1
            size = rate * (1.0 + math.cos(math.pi * k / total)) / 2
            for j, g in enumerate((a.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0))):
                M[j] = 0.9 * M[j] + 0.1 * g
                V[j] = 0.999 * V[j] + 0.001 * g ** 2
                W[j] = W[j] - (size / (1 - 0.9 ** k)) * M[j] / (np.sqrt(V[j] / (1 - 0.999 ** k)) + 1e-8)
    return [w.astype(np.float32) for w in W], losses


def policy_of(W):
    return lambda theta, omega: A.tau_max * forward(W, theta, omega)[2].astype(float)


def make_policy():
    """Trains the network of the video again and writes its numbers to policy.npz."""
    W, _ = train(*(q.ravel() for q in demonstrate(1.0, 4.0, 0)))
    np.savez(POLICY, W1=W[0], b1=W[1], W2=W[2], b2=W[3], W3=W[4], b3=W[5])
    return W


@lru_cache(maxsize=4)                                                    # a slider that comes back finds its result again
def run(hours, push, epochs, seed):
    data = demonstrate(hours, push, seed)
    W, losses = train(*(q.ravel() for q in data), epochs=epochs, seed=seed)
    angles, _ = drive(A, policy_of(W), *starts(A, 400, 100 + seed))
    near = (np.abs(from_top(data[0])) < 0.3) & (np.abs(from_top(data[0]) + data[1] / A.rate) > 0.05)
    return {"data": data, "W": W, "losses": losses, "angles": angles, "stand": int(stands(angles).sum()),
            "teacher": score(A, teacher, 400, 100 + seed), "saves": float(near.mean())}


def report(r, p):
    n = r["data"][0].size
    print(f"demonstrations   {n * DT / 3600:.2f} h: {n:,} examples of angle, speed and torque; pushes up to {p.push:.1f} rad/s")
    print(f"                 the ball is near the top and needs saving in {100 * r['saves']:.1f}% of them")
    print(f"network          {sum(w.size for w in r['W']):,} numbers, {len(r['losses']):,} steps of training")
    print(f"error            {np.sqrt(np.mean(r['losses'][-100:])):.3f} of the motor's largest torque (root mean square)")
    print(f"the test         the teacher keeps the ball up in {r['teacher']} of 400 random starts, the network in {r['stand']}")


def plot(fig, r, p):
    left, right = fig.subplots(1, 2)
    pick = slice(None, None, max(1, r["data"][0].size // 40000))
    phi, omega = np.degrees(from_top(r["data"][0].ravel()[pick])), r["data"][1].ravel()[pick]
    left.plot(phi, omega, ".", ms=1.0, color=pl.MEASURED, alpha=0.5)
    left.set_xlabel("angle from upright [deg]")
    left.set_ylabel("speed [rad/s]")
    left.set_title("Where the demonstrations have been", fontsize=10)
    t = np.arange(len(r["angles"])) * DT
    lines = np.degrees(from_top(r["angles"][:, :25]))
    lines[1:][np.abs(np.diff(lines, axis=0)) > 180] = np.nan  # no line across the picture where the angle wraps
    right.plot(t, lines, lw=0.8, color=pl.STATE, alpha=0.7)
    right.set_xlabel("time [s]")
    right.set_ylabel("angle from upright [deg]")
    right.set_title(f"25 tests of the network: {r['stand']} of 400 stand at the end", fontsize=10)


def verify(r, p):
    """The numbers of the video: the network trained here does what the one in policy.npz does."""
    assert r["data"][0].size == 360000 and sum(w.size for w in r["W"]) == 17153
    assert r["stand"] == 400 and r["teacher"] == 400, (r["stand"], r["teacher"])


EXPERIMENT = Experiment(
    "Learning from demonstrations", run, report, plot, verify=verify, figsize=(11.0, 4.8),
    params=[
        Param("hours", 1.0, 0.05, 2.0, "h", "how long the teacher shows it"),
        Param("push", 4.0, 0.0, 6.0, "rad/s", "the largest push, one every two seconds"),
        Param("epochs", 6, 1, 20, "", "how many times the training goes through the examples"),
        Param("seed", 0, 0, 99, "", "other random starts, pushes and first weights"),
    ],
    tries=[
        ("--push 0", "nobody pushes the ball: the network's error is even smaller, and yet no ball stays up, because nobody showed how "
                     "to correct a mistake"),
        ("--push 1", "small pushes are enough"),
        ("--hours 0.25", "a quarter of the examples, and so a quarter of the training: no ball stays up"),
        ("--hours 0.25 --epochs 20", "the same quarter of an hour, gone through more often: every ball stays up"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
