# 0.8 Git and GitHub: The Full Tutorial

*Two people improve the same robot. Both changes work, and together they break it. How do you find out before the robot
moves?*

This folder has the two algorithms of the video, the small arm that is developed in it, and a program that builds the
repositories of every chapter on your computer, so you can merge, break and repair them yourself. Nothing can go wrong:
a practice repository is only a folder, and you can make a new one at any time.

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e08-git-and-github-the-full-tutorial`.

## The code from the video

[`video_code.py`](video_code.py): Algorithm 0.2, a file's three-way merge.

```python
def matches(O, X):
    """The longest common subsequence of O and X, as {line of O: line of X}."""
    n, m = len(O), len(X)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in reversed(range(n)):
        for j in reversed(range(m)):
            best[i][j] = (best[i + 1][j + 1] + 1 if O[i] == X[j]
                          else max(best[i + 1][j], best[i][j + 1]))
    pairs, i, j = {}, 0, 0
    while i < n and j < m:
        if O[i] == X[j]:
            pairs[i], i, j = j, i + 1, j + 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def merge3(O, A, B):
    """O: the common ancestor, A: our version, B: their version, as lists of lines."""
    in_A, in_B = matches(O, A), matches(O, B)
    chunks, o, a, b = [], 0, 0, 0
    for i in [i for i in in_A if i in in_B] + [len(O)]:   # lines that both sides kept
        j, k = in_A.get(i, len(A)), in_B.get(i, len(B))
        chunks += [(O[o:i], A[a:j], B[b:k]), (O[i:i + 1], A[j:j + 1], B[k:k + 1])]
        o, a, b = i + 1, j + 1, k + 1
    merged = []
    for o_i, a_i, b_i in chunks:
        if a_i == b_i:                             # nobody changed it, or both alike
            merged += a_i
        elif a_i == o_i:                           # only they changed it
            merged += b_i
        elif b_i == o_i:                           # only we changed it
            merged += a_i
        else:                                      # a person decides
            merged += ["<<<<<<<", *a_i, "|||||||", *o_i, "=======", *b_i, ">>>>>>>"]
    return merged


if __name__ == "__main__":
    O = ["link_1: 0.30", "link_2: 0.25", "rate: 100", "kp: 40", "kd: 4", "speed: 1.0"]
    A = ["link_1: 0.30", "link_2: 0.30", "rate: 100", "kp: 40", "kd: 4", "speed: 1.5"]
    B = ["link_1: 0.30", "link_2: 0.25", "rate: 100", "kp: 60", "kd: 4", "speed: 0.8"]
    print("\n".join(merge3(O, A, B)))
```

`python video_code.py` runs it and prints:

```
link_1: 0.30
link_2: 0.30
rate: 100
kp: 60
kd: 4
<<<<<<<
speed: 1.5
|||||||
speed: 1.0
=======
speed: 0.8
>>>>>>>
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `B = ["link_1: 0.30", "link_2: 0.25", "rate: 100", "kp: 60", "kd: 4", "speed: 1.5"]` | both sides chose the same speed: no conflict |
| `B = ["link_1: 0.30", "link_2: 0.25", "rate: 200", "kp: 40", "kd: 4", "speed: 1.0"]` | rate stands beside link_2, which we changed: a conflict, although the two changes have nothing to do with each other |

[`video_code_bisect.py`](video_code_bisect.py): Algorithm 0.3, bisection over commits.

```python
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
```

`python video_code_bisect.py` runs it and prints:

```
commit  50: good
commit  75: bad
commit  62: good
commit  68: bad
commit  65: bad
commit  63: bad
the first bad commit is number 63
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `first_bad = 100` | seven tests, the most for a hundred commits |
| `commits = range(1001)` | ten times as many commits, only three more tests |

## The arm's project

[`project/`](project) holds the files as they are in the first release.

| File | What it is |
|---|---|
| `arm.yaml` | the arm's numbers: two links, the rate and the gains of the controller, the speed of the joints |
| `model.py` | the arm as a model for MuJoCo, made from these numbers |
| `ik.py` | inverse kinematics: the joint angles that bring the tool to a target |
| `test_arm.py` | the test: the simulated arm drives to a target, and has to stop less than 5 mm from it |
| `.gitignore` | what git leaves alone |
| `.github/workflows/test.yml` | the lines that let GitHub run the test on every pull request |

The test needs MuJoCo: `pip install mujoco`.

## Practice repositories

[`practice.py`](practice.py) makes a new folder, `two-link-arm`, next to the course's folder, with the history of one of
the chapters. Your commits get the same names as those in the video, because a commit's name depends only on its content,
its author, its times and its past.

```bash
python practice.py --check
```

builds all of them in a temporary folder and compares them with the video. To get one that
stays, name it: the command `python practice.py start` makes the first. When you want the next one,
move the folder away, delete it, or give the new one another place with `--into`.

| Name | What you get | Try |
|---|---|---|
| `start` | three commits (chapter 6) | `git log --oneline`, then `git show`; change a number, and look at `git status` and `git diff` |
| `merge` | two branches that change the same line (chapter 7) | `git merge stiffer-joints`: a conflict in `arm.yaml`. Decide on a speed, then `git add arm.yaml` and `git commit` |
| `pull` | a branch that git merges without a conflict (chapter 9) | `git merge faster-ik`, then `python test_arm.py`: the tool misses by 50 mm. Find the two lines that don't fit together |
| `release` | everything up to the release v1.0.0 (chapter 10) | `git log --oneline --graph --all`; make a commit, and ask `git describe --dirty` which version you have |
| `bisect` | a hundred commits later, one of them is bad (chapter 11) | the four commands below |

The search for the bad commit, in the folder of `bisect`:

```bash
git bisect start
git bisect bad
git bisect good v1.0.0
git bisect run python test_arm.py
```

Git runs the simulation seven times and names the commit. `git bisect reset` brings you back to the newest version.

## The same road on GitHub

With a free account, you can take the arm through the whole round of chapters 8 and 9.

1. Make the practice repository `pull`, as above.
2. On GitHub, make a new, empty repository, without a page or a license, and copy its address.
3. In the folder of the practice repository, send both branches, with your own address in place of this one:

   ```bash
   git remote add origin https://github.com/your-name/two-link-arm.git
   git push -u origin main faster-ik
   ```

4. Open a pull request from `faster-ik` into `main`. GitHub runs the test by itself, and it fails: 50 mm.
5. Repair `ik.py` on the branch, so that it reads both lengths from `arm.yaml`, as in [`project/ik.py`](project/ik.py).
   Commit and push: the test runs again, and passes. Now read the change once more, and merge.
6. In the repository's settings, protect `main`: a rule can ask for a pull request and for a test that passes.

Two things that surprise many people:

- A pull request that was already open when you added the workflow gets its first test at its next push, or when you close
  and reopen it.
- Git writes your name and e-mail address into every commit, and in a public repository everybody can read them. GitHub
  gives you an address for this purpose that isn't your own: look for *Emails* in the settings of your account.

## Questions

1. Git has merged two branches without a conflict. What does that prove about the robot?
2. Somebody edits one old commit. Why do the names of all later commits change?
3. A tool has written the code, and the test passes. How do you know that the test asks the right question? Change
   `test_arm.py` so that the arm visits three targets: which mistakes does it find now that it couldn't find before?

## To read further

- *Pro Git*, by Scott Chacon and Ben Straub, the book about git, free to read: https://git-scm.com/book/en/v2
- *Learn Git Branching*, a game in the browser, in many languages: https://learngitbranching.js.org/
- GitHub's own first steps, *Hello World*: https://docs.github.com/en/get-started/using-github/hello-world
- *Choose a license*, by GitHub: https://choosealicense.com/
- John Blischak, Emily Davenport and Greg Wilson, *A Quick Introduction to Version Control with Git and GitHub*, 2016:
  https://doi.org/10.1371/journal.pcbi.1004668
- Christian Couder, *Fighting regressions with git bisect*: https://git-scm.com/docs/git-bisect-lk2009
