"""Robotics from the Ground Up - Episode 0.6, "The Map of Physics for Robotics"
A wind tunnel in the computer: the same flow, calm or full of vortices, and one number that decides.

The Reynolds number  Re = U D / nu  compares the inertia of a flow with its viscosity: U is the speed, D the
size of the body, nu the kinematic viscosity. Behind a cylinder the flow is steady at Re = 10. From about
Re = 47 on it swings from side to side, and at Re = 100 it sheds a street of vortices, one after another.

The method is the lattice Boltzmann method. Every cell of a grid holds nine numbers, the share of the fluid
that moves to each neighbour or stays. Each step, the shares move on. Six sums of the nine shares in a cell
say what has arrived: the density, the momentum and the stress. The stress relaxes towards its equilibrium
(how quickly is the viscosity), and the six numbers give the cell its nine new shares. The body is a mask:
where it is, a force stops the fluid, and the sum of those forces is the body's drag and lift.

The grid is coarse and the tunnel small, so that a run takes seconds, and both raise the forces: at Re = 100 the
drag is 1.83, where a cylinder in the open has 1.3 to 1.4. A finer grid (--D 24, about half a minute) gives 1.63,
and a longer tunnel (--length 40) gives 1.71.
"""

import numpy as np
from scipy.signal import find_peaks

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param

C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])   # the nine moves
W = np.array([4 / 9] + 4 * [1 / 9] + 4 * [1 / 36])                                             # their weights
CX, CY, ONE = C[:, 0], C[:, 1], np.ones(9)
SUMS = np.array([ONE, CX, CY, CX * CX - 1 / 3, CY * CY - 1 / 3, CX * CY], dtype=np.float32)    # nine shares to six sums,
SHARES = (W * [ONE, 3 * CX, 3 * CY, 4.5 * CX * CX - 1.5, 4.5 * CY * CY - 1.5, 9 * CX * CY]).T.astype(np.float32)   # and back


def equilibrium(rho, u, v):
    """The nine shares of a fluid with density rho and velocity (u, v), in cells per step."""
    return np.tensordot(SHARES, np.array([rho, rho * u, rho * v, rho * u * u, rho * v * v, rho * u * v]), 1)


class Tunnel:
    """A tunnel of nx times ny cells with a stream of speed U from the left, and a body given by its mask."""

    def __init__(self, nx, ny, U, nu, seed=0):
        self.U, self.shape = U, (ny, nx)
        rng = np.random.default_rng(seed)
        self.u = np.full((ny, nx), U, dtype=np.float32)
        self.v = (1e-3 * U * rng.normal(size=(ny, nx))).astype(np.float32)       # a little disturbance
        self.rho = np.ones((ny, nx), dtype=np.float32)
        self.f = equilibrium(self.rho, self.u, self.v)
        self.keep = 1 - 1 / (3 * nu + 0.5)                                       # the share of the stress that lasts a step
        self.edge = equilibrium(np.ones(1, np.float32), np.full(1, U, np.float32), np.zeros(1, np.float32))

    def step(self, mask, us=0.0, vs=0.0):
        """One step. mask: the body's share of every cell; (us, vs): the body's own velocity there.
        Returns the force of the fluid on the body, (drag, lift), in lattice units."""
        ny, nx = self.shape
        f = np.empty_like(self.f)
        for i, (cx, cy) in enumerate(C):                                         # move: a cell takes in what comes its way
            f[i, 1:-1, 1:-1] = self.f[i, 1 - cy:ny - 1 - cy, 1 - cx:nx - 1 - cx]
        f[:, :, 0] = f[:, 0, :] = f[:, -1, :] = self.edge                        # the stream comes in on the left, holds above
        f[:, :, -1] = f[:, :, -2]                                                #   and below, and goes out on the right
        s = np.tensordot(SUMS, f, 1)
        rho, jx, jy, sxx, syy, sxy = s                                           # what has arrived: density, momentum, stress
        u, v = jx / rho, jy / rho
        sxx -= jx * u                                                            # relax: only a part of the stress beyond
        syy -= jy * v                                                            #   that of equilibrium lasts a step
        sxy -= jx * v
        s[3:] *= self.keep
        ys, xs = self.box                                                        # the body stops the fluid
        m, r = mask[ys, xs], rho[ys, xs]
        du, dv = m * (us - u[ys, xs]), m * (vs - v[ys, xs])
        fx, fy = r * du, r * dv
        u[ys, xs] += du
        v[ys, xs] += dv
        jx[ys, xs] += fx
        jy[ys, xs] += fy
        sxx += jx * u                                                            # the stress of equilibrium, as the fluid moves now
        syy += jy * v
        sxy += jx * v
        self.f = np.tensordot(SHARES, s, 1)
        self.rho, self.u, self.v = rho, u, v
        return -float(fx.sum()), -float(fy.sum())


def disk(tunnel, x, y, D):
    """The mask of a cylinder across the tunnel, with a soft edge of one cell."""
    ny, nx = tunnel.shape
    Y, X = np.mgrid[0:ny, 0:nx]
    m = np.clip(D / 2 - np.hypot(X - x, Y - y) + 0.5, 0, 1).astype(np.float32)
    r = int(D / 2) + 3
    tunnel.box = slice(int(y) - r, int(y) + r + 1), slice(int(x) - r, int(x) + r + 1)
    return m


def vorticity(t):
    """How fast the fluid turns at each point, in units of the stream's speed per cell."""
    return (np.gradient(t.v, axis=1) - np.gradient(t.u, axis=0)) / t.U


def run(Re, D, U, width, length, turns):
    ny, nx, n = int(width * D), int(length * D), int(turns * D / U)
    if nx * ny * n > 2e9:                                                        # the default is a tenth of that
        raise SystemExit("that would compute for a long time: take a smaller D, width, length or turns, or a larger U")
    t = Tunnel(nx, ny, U, U * D / Re)
    m = disk(t, 0.25 * nx, 0.5 * ny + 0.15 * D, D)                               # a little off the middle, to start the swing
    F = np.array([t.step(m) for _ in range(n)])
    cd, cl = 2 * F.T / (U * U * D)
    third, last = cl[n // 2:-n // 4], cl[-n // 4:]                               # the run's third quarter, and its last
    grows = bool(np.ptp(last) > max(1.05 * np.ptp(third), 0.004))
    swings = bool(np.ptp(last) > 0.04) or grows
    tops = find_peaks(cl[n // 2:], distance=2 * D / U, prominence=0.3 * np.ptp(last))[0]    # one top for every pair of vortices
    strouhal = D / U / float(np.mean(np.diff(tops))) if swings and len(tops) > 2 else 0.0
    return {"curl": vorticity(t), "cd": cd, "cl": cl, "t": np.arange(n) * U / D, "D": D,
            "swings": swings, "grows": grows, "low": float(last.min()), "high": float(last.max()), "St": strouhal}


def report(r, p):
    print(f"Re = {p.Re:g}: drag coefficient {r['cd'][-len(r['cd']) // 4:].mean():.2f}")
    if not r["swings"]:
        print("the flow is steady: the lift does not swing, and no vortices leave")
    elif r["St"]:
        print(f"the flow swings: lift between {r['low']:+.2f} and {r['high']:+.2f}")
        print(f"one pair of vortices every {1 / r['St']:.1f} D/U  (Strouhal number {r['St']:.3f})")
        if r["grows"]:
            print("the swing still grows when the run ends: more turns show how far")
    else:
        print("the flow swings, but the run is too short to time it: take more turns")


def plot(fig, r, p):
    ax = fig.subplots(2, 1, height_ratios=[2, 1])
    k = 0.35 / r["D"] * 10
    ax[0].imshow(r["curl"], origin="lower", cmap="coolwarm", vmin=-k, vmax=k,
                 extent=[0, p.length, 0, p.width])
    ax[0].set_title(f"vorticity at Re = {p.Re:g}  (in cylinder diameters)")
    ax[1].plot(r["t"], r["cl"], color=pl.COMMAND, label="lift")
    ax[1].plot(r["t"], r["cd"], color=pl.STATE, label="drag")
    late = slice(len(r["t"]) // 2, None)                                         # the jerk at the start may leave the picture
    ax[1].set_ylim(1.15 * min(r["cl"][late].min(), -0.9), 1.15 * max(r["cd"][late].max(), 3.5))
    ax[1].set_xlabel("time [D/U]")
    ax[1].legend(fontsize=8)


def verify(r, p):
    assert 0.13 < r["St"] < 0.20                                                 # measured in tunnels: 0.16 to 0.17
    assert 1.2 < r["cd"][-len(r["cd"]) // 4:].mean() < 2.0                       # 1.3 to 1.4 in the open, without a coarse grid


EXPERIMENT = Experiment(
    "The Reynolds number: calm water or a street of vortices", run, report, plot, verify=verify, figsize=(9.0, 6.4),
    params=[
        Param("Re", 100.0, 5.0, 200.0, "", "the Reynolds number U D / nu"),
        Param("D", 12, 10, 16, "cells", "the cylinder's diameter"),
        Param("U", 0.1, 0.04, 0.12, "cells/step", "the speed of the stream (keep it well below 0.58, the speed of sound)"),
        Param("width", 8.0, 6.0, 20.0, "D", "the tunnel's width"),
        Param("length", 16.0, 12.0, 40.0, "D", "the tunnel's length"),
        Param("turns", 90.0, 20.0, 200.0, "D/U", "how long it runs"),
    ],
    tries=[
        ("--Re 10", "ten times slower, or smaller, or in a thicker fluid: the street is gone"),
        ("--Re 40", "just below the change: two still vortices sit behind the cylinder"),
        ("--Re 200", "twice as fast: more vortices, closer to the cylinder"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
