"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
A road follower in the style of 1988: a network looks at 30 x 32 pixels of the road and says how to steer.

The first network that steered a van from its camera had 29 hidden neurons and learned from 1,200 pictures of roads that a
computer had drawn. This is a small rebuild of that idea, not the original: it leaves out the van's range finder, and its
path, camera and noise are our own.

    picture    the road seen by a pinhole camera, from the equations of perspective, with noise in every pixel
    teacher    the steering that meets the middle of the road 7 m ahead (pure pursuit, Episode 8.4)
    output     45 neurons, each for one curvature of the path, from sharp left to sharp right. The network learns to raise a
               hill of activity over the right one, and the middle of the hill is the answer
    drive      400 m of a winding path at 0.5 m/s, steered by nothing but the network
"""

from functools import lru_cache

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

ROWS, COLS = 30, 32
HEIGHT, PITCH, VIEW = 1.9, np.radians(16.0), np.radians(62.0)     # the camera: m above the ground, tilt down, width of view
WIDTH = 3.2                                                       # m, the road
AHEAD = 7.0                                                       # m, where the teacher looks
SHARP = 0.14                                                      # 1/m, the sharpest curvature that an output stands for
OUT = np.linspace(-SHARP, SHARP, 45)
LENGTH, TICK = 400.0, 0.5 * 0.75                                  # m; m between two pictures: 0.5 m/s, a picture every 0.75 s


# ---------------------------------------------------------------- the camera: where each pixel meets the ground
def ground():
    """For every pixel the point of the ground it sees: ahead and to the left [m]; nan above the horizon."""
    f = (COLS / 2) / np.tan(VIEW / 2)
    v, u = np.mgrid[0:ROWS, 0:COLS]
    right, down = (u + 0.5 - COLS / 2) / f, (v + 0.5 - ROWS / 2) / f
    fall = np.sin(PITCH) + down * np.cos(PITCH)                   # how fast the ray goes down, for 1 m along the axis
    along = np.where(fall > 0.02, HEIGHT / np.maximum(fall, 0.02), np.nan)
    return along * (np.cos(PITCH) - down * np.sin(PITCH)), -along * right


X, Y = ground()


def picture(offset, heading, bend, rng=None, noise=0.08, light=None):
    """What the camera sees: the van stands offset [m] to the left of the road's middle and points heading [rad] to the left
    of it; the road bends with the curvature bend [1/m]. Arrays give several pictures. Without a light, each has one by chance."""
    offset, heading, bend = (np.atleast_1d(a)[:, None, None] for a in (offset, heading, bend))
    middle = -offset - np.tan(heading) * X + bend * X ** 2 / 2    # the middle of the road, to the van's left
    edge = np.abs(Y - middle) - WIDTH / 2
    road = 1.0 / (1.0 + np.exp(np.clip(edge / 0.12, -40, 40)))
    im = np.where(np.isfinite(X), 0.22 + 0.62 * road, 0.45)       # grass, road, and above the horizon the sky
    if rng is not None:
        light = rng.uniform(0.75, 1.15, (len(im), 1, 1)) if light is None else light
        im = im * light + rng.normal(0.0, noise, im.shape)
    return np.clip(im, 0.0, 1.0)


def steer(offset, heading, bend):
    """The teacher: the curvature of the arc that meets the middle of the road AHEAD metres in front of the van."""
    return 2.0 * (-offset - np.tan(heading) * AHEAD + bend * AHEAD ** 2 / 2) / AHEAD ** 2


# ---------------------------------------------------------------- the network
def hill(curvature):
    return np.exp(-0.5 * ((OUT - np.atleast_1d(curvature)[:, None]) / 0.016) ** 2)


def look(W, im):
    """29 hidden neurons and 45 output neurons for pictures of the shape (n, 30, 32)."""
    x = im.reshape(len(im), -1)
    x = x - x.mean(axis=1, keepdims=True)
    h = np.tanh(x @ W[0] + W[1])
    return x, h, h @ W[2] + W[3]


def answer(out):
    """The curvature under the middle of the hill."""
    best = OUT[out.argmax(axis=1)][:, None]
    w = np.clip(out, 0, None) * (np.abs(OUT - best) < 0.045)
    return (w * OUT).sum(axis=1) / w.sum(axis=1)


def lessons(n, seed):
    """n pictures of random roads, and the teacher's steering for each."""
    rng = np.random.default_rng(seed)
    offset, heading, bend = rng.uniform(-1.1, 1.1, n), np.radians(rng.uniform(-14, 14, n)), rng.uniform(-0.05, 0.05, n)
    return picture(offset, heading, bend, rng), np.clip(steer(offset, heading, bend), OUT[0], OUT[-1])


def train(pictures=1200, epochs=40, seed=0, hidden=29):
    im, goal = lessons(pictures, seed)
    rng = np.random.default_rng(seed + 1)
    W = [rng.normal(0, 0.05, (ROWS * COLS, hidden)), np.zeros(hidden), rng.normal(0, 0.1, (hidden, len(OUT))), np.zeros(len(OUT))]
    M, V, k, target = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W], 0, hill(goal)
    for epoch in range(epochs):
        order = rng.permutation(pictures)
        for i in range(0, pictures - 23, 24):
            j = order[i:i + 24]
            x, h, out = look(W, im[j])
            e = 2 * (out - target[j]) / len(j)
            back = (e @ W[2].T) * (1 - h ** 2)
            k += 1
            for w, m, v, g in zip(W, M, V, (x.T @ back, back.sum(0), h.T @ e, e.sum(0))):      # Adam (Episode 14.2)
                m += 0.1 * (g - m)
                v += 0.001 * (g * g - v)
                w -= 2e-3 * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    return W


# ---------------------------------------------------------------- the drive
def way(ds=0.05):
    """The path: its curvature along its length, and its points and headings."""
    s = np.arange(0.0, LENGTH + 20.0, ds)
    bend = 0.030 * np.sin(s / 13.0) + 0.018 * np.sin(s / 5.7 + 1.0) - 0.004
    a = np.concatenate([[0.0], np.cumsum(bend[:-1] * ds)])
    x, y = (np.concatenate([[0.0], np.cumsum(f(a[:-1] + bend[:-1] * ds / 2) * ds)]) for f in (np.cos, np.sin))
    return s, bend, a, x, y


def drive(W, seed=7):
    """The van on the path, steered by the network. For every picture: way, offset, picture, hidden, output, curvature, pose."""
    s, bend, a, x, y = way()
    rng = np.random.default_rng(seed)
    px, py, pa, out = x[0], y[0] + 0.3, a[0], []
    i = 0
    while s[i] < LENGTH:
        near = slice(max(i - 60, 0), i + 200)
        i = near.start + int(np.argmin((x[near] - px) ** 2 + (y[near] - py) ** 2))
        offset = -(px - x[i]) * np.sin(a[i]) + (py - y[i]) * np.cos(a[i])
        light = 0.95 + 0.2 * np.sin(s[i] / 19.0)                                     # sun and clouds: it changes slowly
        im = picture(offset, pa - a[i], bend[min(i + 100, len(bend) - 1)], rng, light=light)     # the bend a few metres ahead
        _, h, o = look(W, im)
        k = float(answer(o)[0])
        out.append((s[i], offset, im[0], h[0], o[0], k, px, py, pa))
        for _ in range(5):
            pa += k * TICK / 5
            px += np.cos(pa) * TICK / 5
            py += np.sin(pa) * TICK / 5
        if abs(offset) > 4.0:
            break
    return [np.array(c) for c in zip(*out)]


@lru_cache(maxsize=16)                                                   # a slider that comes back finds its result again
def run(pictures, epochs, seed):
    W = train(pictures, epochs, seed)
    im, goal = lessons(500, 1000 + seed)
    return {"W": W, "drive": drive(W), "miss": answer(look(W, im)[2]) - goal, "path": way()}


def report(r, p):
    s, offset = r["drive"][0], r["drive"][1]
    print(f"new pictures  the steering is off by {np.abs(r['miss']).mean():.4f} 1/m on average (the scale goes from {OUT[0]:.2f} to {OUT[-1]:.2f})")
    on = s[-1] >= LENGTH - 1 and np.abs(offset).max() < WIDTH / 2
    print(f"the drive     {s[-1]:.0f} m, {np.sqrt(np.mean(offset ** 2)):.2f} m beside the middle (root mean square), {np.abs(offset).max():.2f} m at most; the road is {WIDTH:.1f} m wide: "
          + ("it stays on the road" if on else "it leaves the road"))


def plot(fig, r, p):
    left, right = fig.subplots(1, 2, width_ratios=[1, 1.6])
    left.imshow(r["drive"][2][100], cmap="gray", vmin=0, vmax=1)
    left.set_title("what the network sees", fontsize=10)
    left.set_axis_off()
    _, _, _, x, y = r["path"]
    right.plot(x, y, color="0.75", lw=5, solid_capstyle="round", label="the path")
    right.plot(r["drive"][6], r["drive"][7], color=pl.STATE, lw=1.6, label="the van")
    right.set_aspect("equal")
    right.set_xlabel("[m]")
    right.legend(fontsize=8)


def verify(r, p):
    assert r["drive"][0][-1] >= LENGTH - 1 and np.abs(r["drive"][1]).max() < 0.8, np.abs(r["drive"][1]).max()
    assert np.abs(r["miss"]).mean() < 0.012, np.abs(r["miss"]).mean()


EXPERIMENT = Experiment(
    "A road follower of 1988, rebuilt", run, report, plot, verify=verify, figsize=(11.0, 4.6),
    params=[
        Param("pictures", 1200, 24, 5000, "", "pictures to learn from"),
        Param("epochs", 40, 1, 80, "", "times that the network sees all of them"),
        Param("seed", 0, 0, 99, "", "which pictures"),
    ],
    tries=[
        ("--pictures 100", "a hundred pictures instead of 1,200: it still follows the road, less exactly"),
        ("--epochs 3", "three rounds of training instead of forty: it steers a little less exactly, and it stays on the road"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
