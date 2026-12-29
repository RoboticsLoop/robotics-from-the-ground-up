"""Episode 0.8, the code from the video: Algorithm 0.3, bisection over commits."""


def bisect(c, test):
    """The first bad commit: c[0] is good, c[-1] is bad."""
    a, b = 0, len(c) - 1      # always: c[a] good, c[b] bad
    while b - a > 1:
        m = (a + b) // 2
        if test(c[m]):
            a = m             # the fault came later
        else:
            b = m             # the fault is here, or earlier
    return c[b]


if __name__ == "__main__":
    first_bad = 63
    commits = range(101)

    def test(commit):         # in the video: the simulated arm
        print(f"commit {commit:3d}: {'good' if commit < first_bad else 'bad'}")
        return commit < first_bad

    print("the first bad commit is number", bisect(commits, test))

# Change a number and run it again:
#   first_bad = 100         seven tests, the most for a hundred commits
#   commits = range(1001)   ten times as many commits, only three more tests
