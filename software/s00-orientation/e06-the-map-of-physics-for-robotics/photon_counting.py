"""Robotics from the Ground Up - Episode 0.6, "The Map of Physics for Robotics"
A picture is a count: light arrives in photons, and they arrive at random.

A pixel that expects N photons counts a random number (a Poisson distribution) with the mean N and the standard
deviation sqrt(N). So the picture's signal-to-noise ratio is sqrt(N): four times the light for a picture that is
twice as clean. No better camera helps against that, only more photons: more light, a longer exposure, a wider
lens, or pixels added together.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def scene(n):
    """A test picture of n x n pixels, from 0 (dark) to 1 (bright): a ball and a box on a floor."""
    y, x = np.mgrid[0:n, 0:n] / n
    s = 0.25 + 0.25 * (y > 0.7) * (1 - 0.6 * np.abs(x - 0.5))
    r2 = ((x - 0.35) ** 2 + (y - 0.52) ** 2) / 0.21**2
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    ball = np.clip(0.75 * nz - 0.55 * (x - 0.35) / 0.21 - 0.55 * (y - 0.52) / 0.21, 0.08, 1)
    s = np.where(r2 < 1, ball, s)
    return np.where((x > 0.64) & (x < 0.88) & (y > 0.42) & (y < 0.74), 0.85 - 0.5 * (x > 0.78), s)


def expose(picture, photons, seed):
    """What the pixels count, when a white one expects `photons`."""
    return np.random.default_rng(seed).poisson(picture * photons)


def run(photons, n, bin, seed):
    s = scene(n)
    c = expose(s, photons, seed)
    if bin > 1:                                                          # add neighbouring pixels together
        k = n // bin * bin
        c, s = (a[:k, :k].reshape(k // bin, bin, k // bin, bin).sum(axis=(1, 3)) for a in (c, s))
    white = np.random.default_rng(seed + 1).poisson(photons * bin**2, 100000)
    return {"s": s, "c": c, "mean": white.mean(), "std": white.std()}


def report(r, p):
    print(f"a white pixel counts {r['mean']:.1f} photons, give or take {r['std']:.1f}")
    print(f"signal to noise: {r['mean'] / r['std']:.1f}   (sqrt(N) = {np.sqrt(p.photons * p.bin**2):.1f})")


def plot(fig, r, p):
    ax = fig.subplots(1, 2)
    ax[0].imshow(r["s"], cmap="gray", vmin=0)
    ax[0].set_title("the scene")
    ax[1].imshow(r["c"], cmap="gray", vmin=0, vmax=1.3 * p.photons * p.bin**2)
    ax[1].set_title(f"photons expected in a white pixel: {p.photons * p.bin**2:g}")
    for a in ax:
        a.set_axis_off()


def verify(r, p):
    assert abs(r["std"] - np.sqrt(p.photons)) < 0.02 * np.sqrt(p.photons)


EXPERIMENT = Experiment(
    "Counting photons: why dark pictures are grainy", run, report, plot, verify=verify, figsize=(8.0, 4.2),
    params=[
        Param("photons", 100.0, 0.1, 100000.0, "", "how many photons a white pixel expects"),
        Param("n", 240, 40, 800, "pixels", "the picture's size"),
        Param("bin", 1, 1, 8, "pixels", "add up blocks of so many pixels a side"),
        Param("seed", 0, 0, 9999, "", "random numbers"),
    ],
    tries=[
        ("--photons 1", "one photon for a white pixel: you still see the ball"),
        ("--photons 10000", "a clean picture: off by one part in a hundred"),
        ("--photons 1 --bin 4", "sixteen pixels in one: fewer pixels, four times cleaner"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
