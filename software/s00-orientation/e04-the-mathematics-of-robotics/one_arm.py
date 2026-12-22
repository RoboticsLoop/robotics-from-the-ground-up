"""Robotics from the Ground Up - Episode 0.4, "The Mathematics of Robotics"
One arm of two joints, and what each field of mathematics says about it.

    p = f(q)                      forward kinematics: the angles of the joints give the place of the hand
    p_dot = J(q) q_dot            multivariable calculus: the Jacobian J_ij = d f_i / d q_j
    det J = L1 L2 sin(q2)         how much the map scales area; zero when the arm is straight
    J = U S V^T                   linear algebra: a circle of joint speeds becomes an ellipse of hand speeds
    Sigma_p = J Sigma_q J^T       probability: what noise in the joints does at the hand, to first order
    delta = -J^+ r                optimization: Gauss-Newton on the residual r = f(q) - target finds the angles
    min of integral ||q'''||^2    calculus of variations: from rest to rest, a quintic in time has the least jerk

The noise is also sampled (Monte Carlo) and compared with J Sigma_q J^T, which is a linearization: it is good
for a degree, and visibly wrong for twenty.
"""

import numpy as np

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def fk(q, L1=1.0, L2=0.7):
    """Elbow and hand [m] for the angles q [rad]; q may be an array (..., 2)."""
    q = np.asarray(q, float)
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    elbow = np.stack([L1 * np.cos(a), L1 * np.sin(a)], axis=-1)
    return elbow, elbow + np.stack([L2 * np.cos(b), L2 * np.sin(b)], axis=-1)


def jacobian(q, L1=1.0, L2=0.7):
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([[-L1 * s1 - L2 * s12, -L2 * s12], [L1 * c1 + L2 * c12, L2 * c12]])


def ik(x, y, L1=1.0, L2=0.7, elbow_up=True):
    """The angles that put the hand on (x, y), in closed form."""
    c2 = np.clip((x * x + y * y - L1**2 - L2**2) / (2 * L1 * L2), -1.0, 1.0)
    q2 = -np.arccos(c2) if elbow_up else np.arccos(c2)
    return np.array([np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2)), q2])


def min_jerk(q_start, q_end, T, t):
    """The move from rest to rest with the least jerk: angle, speed, acceleration at t."""
    s = np.clip(np.asarray(t, float) / T, 0.0, 1.0)[..., None]
    d = np.asarray(q_end, float) - np.asarray(q_start, float)
    return (q_start + d * (10 * s**3 - 15 * s**4 + 6 * s**5), d * (30 * s**2 - 60 * s**3 + 30 * s**4) / T,
            d * (60 * s - 180 * s**2 + 120 * s**3) / T**2)


def gauss_newton(q, target, L1=1.0, L2=0.7, steps=8):
    """Inverse kinematics: q <- q - J^+ (f(q) - target). Returns every q, from the first on."""
    out = [np.array(q, float)]
    for _ in range(steps):
        r = fk(out[-1], L1, L2)[1] - target
        out.append(out[-1] - np.linalg.pinv(jacobian(out[-1], L1, L2)) @ r)
    return np.array(out)


def run(q1, q2, L1, L2, noise, speed, x_t, y_t, N, seed):
    q = np.radians([q1, q2])
    J = jacobian(q, L1, L2)
    U, S, Vt = np.linalg.svd(J)
    Sigma_p = np.radians(noise) ** 2 * J @ J.T
    samples = fk(q + np.radians(noise) * np.random.default_rng(seed).normal(size=(N, 2)), L1, L2)[1]
    reach = np.array([L1 + L2 - d for d in (0.5, 0.2, 0.1, 0.05, 0.01, 0.001)])     # towards the straight arm,
    reach = reach[reach > abs(L1 - L2) + 1e-3]                                      # from outside of the folded one
    out = []
    for r in reach:
        a = ik(r, 0.0, L1, L2)
        Ja = jacobian(a, L1, L2)
        out.append([np.degrees(a[1]), np.linalg.svd(Ja)[1][1], *np.degrees(np.linalg.solve(Ja, [speed, 0.0]))])
    target = np.array([x_t, y_t])
    qs = gauss_newton(q, target, L1, L2)
    return {"q": q, "p": fk(q, L1, L2)[1], "J": J, "U": U, "S": S, "Vt": Vt, "Sigma_p": Sigma_p, "samples": samples,
            "Sigma_mc": np.cov(samples.T), "reach": reach, "stretch": np.array(out), "qs": qs,
            "errors": np.linalg.norm(fk(qs, L1, L2)[1] - target, axis=1)}


def axes(Sigma):
    """The half axes of a covariance's one-sigma ellipse, the long one first."""
    return np.sqrt(np.linalg.eigvalsh(Sigma).clip(0))[::-1]                         # 0 may come out as -1e-19


def report(r, p):
    det = round(np.linalg.det(r["J"]), 3) + 0.0, round(p.L1 * p.L2 * np.sin(r["q"][1]), 3) + 0.0                # no -0.000
    condition = f"{r['S'][0] / r['S'][1]:.1f}" if r["S"][1] > 1e-12 * r["S"][0] else "infinite"
    print(f"q = ({p.q1:g}, {p.q2:g}) deg puts the hand at ({r['p'][0]:.3f}, {r['p'][1]:.3f}) m")
    print(f"J = [[{r['J'][0, 0]:.3f}, {r['J'][0, 1]:.3f}], [{r['J'][1, 0]:.3f}, {r['J'][1, 1]:.3f}]] m,   det J = "
          f"{det[0]:.3f} = L1 L2 sin(q2) = {det[1]:.3f}")
    print(f"singular values {r['S'][0]:.3f} and {r['S'][1]:.3f} m, condition number {condition}")
    a, b = 1000 * axes(r["Sigma_p"]), 1000 * axes(r["Sigma_mc"])
    print(f"{p.noise:g} deg of noise in each joint: {a[0]:.1f} x {a[1]:.1f} mm at the hand (J Sigma J^T), "
          f"{b[0]:.1f} x {b[1]:.1f} mm ({p.N} samples)\n")
    print(f"the hand moves outwards at {p.speed:g} m/s, along x:")
    for d, (q2, s, w1, w2) in zip(r["reach"], r["stretch"]):
        print(f"  hand at {d:.3f} m   q2 = {q2:6.1f} deg   smallest singular value {s:.3f} m   "
              f"joint speeds {w1:7.1f} and {w2:6.1f} deg/s")
    print(f"\ninverse kinematics to ({p.x_t:g}, {p.y_t:g}) m by Gauss-Newton, distance to the target in mm:")
    print("  " + "  ".join(f"{1000 * e:.2f}" for e in r["errors"][:7]))


def plot(fig, r, p):
    ax = fig.subplots(1, 3)
    t = np.linspace(0, 2 * np.pi, 200)
    circle = np.stack([np.cos(t), np.sin(t)])
    for q, a in zip(r["qs"], np.linspace(0.25, 1.0, len(r["qs"]))):
        e, h = fk(q, p.L1, p.L2)
        ax[0].plot([0, e[0], h[0]], [0, e[1], h[1]], "-o", color=pl.STATE, alpha=a, lw=2, ms=4)
    ax[0].plot(p.x_t, p.y_t, "x", color=pl.TARGET, ms=10, mew=2)
    ax[0].set_title("Gauss-Newton finds the angles")
    e, h = fk(r["q"], p.L1, p.L2)
    ell = h[:, None] + 0.3 * r["J"] @ circle
    ax[1].plot([0, e[0], h[0]], [0, e[1], h[1]], "-o", color=pl.STATE, lw=3)
    ax[1].plot(*ell, color=pl.COMMAND, label="hand speeds for joint speeds of 0.3 rad/s")
    ax[1].set_title("J = U S V^T")
    ax[1].legend(fontsize=7, loc="lower left")
    ax[2].plot(*(1000 * (r["samples"][:3000] - r["p"])).T, ".", color=pl.MEASURED, ms=2, alpha=0.5)
    ax[2].plot(*(2000 * np.radians(p.noise) * r["J"] @ circle), color=pl.COMMAND, label="J Sigma J^T, 2 sigma")
    ax[2].set_title(f"{p.noise:g} deg of noise, at the hand [mm]")
    ax[2].legend(fontsize=7)
    for a in ax:
        a.set_aspect("equal")


def verify(r, p):
    """The numbers of the video, the Jacobian against differences, and the least jerk against other moves."""
    h = 1e-6
    num = np.stack([(fk(r["q"] + d)[1] - fk(r["q"] - d)[1]) / (2 * h) for d in h * np.eye(2)], axis=1)
    assert np.allclose(num, r["J"], atol=1e-8)
    assert abs(np.linalg.det(r["J"]) - p.L1 * p.L2 * np.sin(r["q"][1])) < 1e-12
    assert np.allclose(axes(r["Sigma_p"]) * 1000, [24.6, 8.5], atol=0.05)
    assert np.allclose(axes(r["Sigma_mc"]), axes(r["Sigma_p"]), rtol=0.03)
    assert r["errors"][5] < 1e-4 and np.allclose(fk(ik(p.x_t, p.y_t))[1], [p.x_t, p.y_t])
    t = np.linspace(0, 1, 20001)
    jerk = lambda x: np.sum(np.diff(x, 3) ** 2) / (t[1] - t[0]) ** 5
    best = min_jerk(np.zeros(1), np.ones(1), 1.0, t)[0][:, 0]
    for k in (1, 2, 3):                                   # another move from rest to rest: more jerk
        assert jerk(best + 0.05 * (t * (1 - t)) ** 3 * np.sin(k * np.pi * t) * 64) > jerk(best)


EXPERIMENT = Experiment(
    "One arm, many fields", run, report, plot, verify=verify, figsize=(12.0, 4.4),
    params=[
        Param("q1", 60.0, -180.0, 180.0, "deg", "first joint"),
        Param("q2", -80.0, -180.0, 180.0, "deg", "second joint; 0 is a straight arm"),
        Param("L1", 1.0, 0.2, 2.0, "m", "first link"),
        Param("L2", 0.7, 0.2, 2.0, "m", "second link"),
        Param("noise", 1.0, 0.0, 30.0, "deg", "noise in each joint (standard deviation)"),
        Param("speed", 0.1, 0.01, 1.0, "m/s", "speed of the hand towards the straight arm"),
        Param("x_t", 1.2, -1.7, 1.7, "m", "target of the inverse kinematics, x"),
        Param("y_t", -0.3, -1.7, 1.7, "m", "target of the inverse kinematics, y"),
        Param("N", 20000, 100, 200000, "", "samples of the noise"),
        Param("seed", 1, 1, 100, "", "random seed"),
    ],
    tries=[
        ("--q2 -5", "almost straight: one singular value is nearly zero, and the noise at the hand is almost a line"),
        ("--noise 20", "a lot of noise: the samples bend into an arc, and J Sigma J^T no longer describes them"),
        ("--x_t 1.6 --y_t 0.9", "a target out of reach (1.84 m away): Gauss-Newton jumps about and finds nothing"),
        ("--speed 0.01", "ten times slower: the joint speeds near the straight arm shrink ten times, but they still have no limit"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
