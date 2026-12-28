"""Robotics from the Ground Up - Episode 0.9, "If AI Can Drive the Robot, Why Learn the Fundamentals?"
What a demonstration proves: the success rate behind k successes in n trials.

If the robot's true success rate is p, and its trials are independent, n successes in n trials happen with the probability
p^n. Ten out of ten is no miracle for a robot with p = 0.8: it happens in one demonstration of nine. The 95% confidence
bound is the p at which the result would happen only once in twenty times:

    p_low^n = 0.05,     p_low = 0.05^(1/n)

With failures too, the bound is the p at which k successes or more have a probability of 5% (Clopper and Pearson, 1934).
After no success at all there is only an upper bound, where (1 - p)^n = 0.05.

To say which of two policies is better takes many more trials. The second half counts how often Fisher's exact test, at 5%,
sees the difference between two robots with the true rates p_a and p_b. And a long task multiplies: steps that work with the
probability q each, one after the other, all work with q^steps.
"""

import numpy as np
from scipy.stats import beta, binom, hypergeom

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def lower_bound(k, n, confidence=0.95):
    """The success rate that k of n trials prove, with this confidence."""
    return 0.0 if k == 0 else float(beta.ppf(1 - confidence, k, n - k + 1))


def upper_bound(n, confidence=0.95):
    """The success rate that n failures in a row still allow, with this confidence."""
    return 1 - (1 - confidence) ** (1 / n)


def fisher(a, b, n):
    """The two-sided p-value of Fisher's exact test for a and b successes in n trials each."""
    x = np.arange(max(0, a + b - n), min(n, a + b) + 1)
    chance = hypergeom.pmf(x, 2 * n, a + b, n)
    return float(chance[chance <= hypergeom.pmf(a, 2 * n, a + b, n) * (1 + 1e-9)].sum())


def told_apart(p_a, p_b, n, level=0.05):
    """How often the test sees the difference: the exact sum over all results of the two sets of trials."""
    chance_a, chance_b = binom.pmf(np.arange(n + 1), n, p_a), binom.pmf(np.arange(n + 1), n, p_b)
    total = 0.0
    for a in range(n + 1):
        for b in range(n + 1):
            weight = chance_a[a] * chance_b[b]
            if weight > 1e-12 and fisher(a, b, n) < level:
                total += weight
    return float(total)


def run(k, n, p_a, p_b, trials, q, steps):
    if k > n:
        raise SystemExit("more successes than trials")
    rate = np.linspace(0.0, 1.0, 401)
    return {"bound": lower_bound(k, n) if k else upper_bound(n), "rate": rate,
            "chance": binom.sf(k - 1, n, rate) if k else binom.pmf(0, n, rate),
            "apart": told_apart(p_a, p_b, trials), "chain": q ** np.arange(steps + 1)}


def percent(rate):
    return f"{100 * rate:.4g}%"                                            # 95%, 99.5%


def report(r, p):
    side, equal = "above" if p.k else "below", ", although they are equally good" if p.p_a == p.p_b else ""
    steps = f"{p.steps} steps" if p.steps > 1 else "1 step"
    print(f"{f'{p.k} of {p.n}':<12} with 95% confidence the true success rate is {side} {100 * r['bound']:.1f}%")
    print(f"comparing    {percent(p.p_a)} and {percent(p.p_b)}, {p.trials} trials each: told apart in {100 * r['apart']:.1f}% of the comparisons{equal}")
    print(f"a long task  {steps}, and each works {percent(p.q)} of the time: all of them work in {100 * r['chain'][-1]:.1f}%")


def plot(fig, r, p):
    left, right = fig.subplots(1, 2)
    left.plot(100 * r["rate"], 100 * r["chance"], color=pl.MEASURED)
    left.axhline(5.0, color=pl.TARGET, ls="--", lw=1)
    left.axvline(100 * r["bound"], color=pl.TARGET, ls="--", lw=1)
    left.set_xlabel("true success rate [%]")
    so_many = "no success" if p.k == 0 else f"{p.k} or more successes" if p.k < p.n else f"{p.k} success{'es' * (p.k > 1)}"
    left.set_ylabel(f"chance of {so_many} in {p.n} [%]")
    left.set_title(f"{'above' if p.k else 'below'} {100 * r['bound']:.1f}%, with 95% confidence", fontsize=10)
    right.step(range(p.steps + 1), 100 * r["chain"], where="mid", color=pl.COMMAND)
    right.set_ylim(0, 102)
    right.set_xlabel("steps in a row")
    right.set_ylabel("the whole task works [%]")


def verify(r, p):
    """The numbers of the video."""
    for n, low in ((3, 36.8), (10, 74.1), (50, 94.2)):
        assert abs(100 * lower_bound(n, n) - low) < 0.05 and abs(lower_bound(n, n) - 0.05 ** (1 / n)) < 1e-9, n
    assert abs(100 * r["apart"] - 19.5) < 0.05 and abs(100 * told_apart(0.8, 0.9, 200) - 76.8) < 0.05, r["apart"]
    assert abs(100 * r["chain"][-1] - 59.9) < 0.05 and abs(100 * 0.95 ** 50 - 7.7) < 0.05


EXPERIMENT = Experiment(
    "What a demo proves", run, report, plot, verify=verify, figsize=(11.0, 4.6),
    params=[
        Param("k", 10, 0, 200, "", "successes in the demonstration"),
        Param("n", 10, 1, 200, "", "trials in the demonstration"),
        Param("p_a", 0.8, 0.0, 1.0, "", "true success rate of one policy"),
        Param("p_b", 0.9, 0.0, 1.0, "", "true success rate of another one"),
        Param("trials", 50, 5, 200, "", "trials of each in the comparison"),
        Param("q", 0.95, 0.5, 1.0, "", "how often one step of a long task works"),
        Param("steps", 10, 1, 100, "", "steps of the long task"),
    ],
    tries=[
        ("--k 3 --n 3", "three out of three: the limit is only 37%"),
        ("--trials 200", "four times as many trials: the difference shows three times out of four"),
        ("--p_a 0.5 --trials 20", "a big difference needs few trials"),
        ("--q 0.99 --steps 50", "fifty steps in a row need each step to work 99 times out of 100, for 60%"),
    ],
)

if __name__ == "__main__":
    EXPERIMENT.main()
