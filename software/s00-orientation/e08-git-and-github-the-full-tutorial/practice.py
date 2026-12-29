"""Robotics from the Ground Up - Episode 0.8, "Git and GitHub: The Full Tutorial"
Practice repositories: the arm's project with the history that the video shows, for you to change, merge and break.

    python practice.py start      the project after its first three commits (chapter 6)
    python practice.py merge      two branches that change the same line; try: git merge stiffer-joints (chapter 7)
    python practice.py pull       a branch that git merges without a conflict, and the arm misses by 50 mm;
                                  try: git merge faster-ik (chapter 9)
    python practice.py release    everything up to the first release, v1.0.0 (chapter 10)
    python practice.py bisect     a hundred commits later, and one of them is bad (chapter 11)
    python practice.py --check    build all five in a temporary folder, and compare them with the video

Each one makes a new folder, two-link-arm, next to the course's folder (--into names another place), because a
repository inside another one is confusing. It needs git. The project's test needs MuJoCo as well (pip install mujoco).
Nothing goes to the internet, and your git settings stay as they are.

A commit's name depends only on its content, its author, its times and its past. So your commits have the same names as
those in the video.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "project"                                 # the files as they are in the release
ANA, BEN = ("Ana", "ana@example.com"), ("Ben", "ben@example.com")
# Your own git settings stay out of these commands: they could change a commit's name, or stop a merge.
ALONE = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
SETTINGS = ("core.autocrlf=false", "core.excludesFile=", "core.attributesFile=", f"core.hooksPath={os.devnull}",
            "commit.gpgsign=false", "tag.gpgsign=false", "merge.ff=true", "safe.directory=*")
GIT = ("git", *(word for setting in SETTINGS for word in ("-c", setting)))

IK_BY_STEPS = '''"""Inverse kinematics: the joint angles that bring the tool to a target."""

import numpy as np


def ik(arm, target):
    """Newton's method: fifty steps, each with the arm's Jacobian."""
    L1, L2 = arm["link_1"], arm["link_2"]
    q = np.array([0.3, 0.9])
    for _ in range(50):
        a, b = q[0], q[0] + q[1]
        tool = np.array([L1 * np.cos(a) + L2 * np.cos(b), L1 * np.sin(a) + L2 * np.sin(b)])
        J = np.array([[-tool[1], -L2 * np.sin(b)], [tool[0], L2 * np.cos(b)]])
        q = q + np.linalg.solve(J, target - tool)
    return q
'''
IK_IN_ONE_STEP = (PROJECT / "ik.py").read_text(encoding="utf-8")
LENGTHS = '    L1, L2 = arm["link_1"], arm["link_2"]\n'
IK_WITH_FIXED_LENGTHS = IK_IN_ONE_STEP.replace(LENGTHS, "").replace(
    "import numpy as np\n", "import numpy as np\n\nL1, L2 = 0.30, 0.25  # m\n")
LICENSE = """MIT License

Copyright (c) 2026 Jorge Vilchis (Robotics Loop)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


class Repo:
    """A repository in a folder of its own. Every commit has a person and a time of its own: its name is always the same."""

    def __init__(self, path: Path, new: bool = True):
        self.path = path
        if new:
            path.mkdir(parents=True)                       # an error if it exists: nothing is overwritten
            self.git("init", "--quiet", "--initial-branch=main", "--object-format=sha1")

    def git(self, *args: str, who=ANA, when: str = "2026-09-14T10:00:00-0400", put_in: str = "") -> str:
        """One git command. when: the author's time; put_in: the time at which the commit was made, if it is another one."""
        env = {**os.environ, **ALONE, "GIT_AUTHOR_NAME": who[0], "GIT_AUTHOR_EMAIL": who[1], "GIT_AUTHOR_DATE": when,
               "GIT_COMMITTER_NAME": who[0], "GIT_COMMITTER_EMAIL": who[1], "GIT_COMMITTER_DATE": put_in or when}
        return subprocess.run([*GIT, *args], cwd=self.path, env=env, check=True, capture_output=True,
                              text=True).stdout.strip()

    def read(self, name: str) -> str:
        return (self.path / name).read_text(encoding="utf-8")

    def write(self, name: str, text: str) -> None:
        file = self.path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8", newline="\n")

    def put(self, **numbers) -> None:
        """New values in arm.yaml: put(speed="1.0")."""
        lines = self.read("arm.yaml").splitlines()
        for name, value in numbers.items():
            i = next(i for i, line in enumerate(lines) if line.startswith(f"{name}:"))
            lines[i] = f"{f'{name}: {value}':<15}" + lines[i][lines[i].index("#"):]
        self.write("arm.yaml", "\n".join(lines) + "\n")

    def find(self, title: str, where: str = "--all") -> str:
        """The name of the newest commit with this title."""
        rows = (row.split(" ", 1) for row in self.git("log", where, "--format=%H %s").splitlines())
        return next(name for name, words in rows if words == title)

    def commit(self, when: str, who, *message: str, put_in: str = "") -> str:
        self.git("add", "--all")
        self.git("commit", "--quiet", *(a for m in message for a in ("-m", m)), who=who, when=when, put_in=put_in)
        return self.git("rev-parse", "HEAD")


# ---------------------------------------------------------------- the history, part by part
def start(r: Repo) -> None:
    """Chapter 6: Ana's first three commits."""
    for name in ("arm.yaml", "model.py", "test_arm.py"):
        r.write(name, (PROJECT / name).read_text(encoding="utf-8"))
    r.write("ik.py", IK_BY_STEPS)
    r.put(link_2="0.25", kp="40", speed="0.5")
    r.commit("2026-09-14T10:00:00-0400", ANA, "Add the two-link arm and its test")
    r.write(".gitignore", (PROJECT / ".gitignore").read_text(encoding="utf-8"))
    r.commit("2026-09-14T10:20:00-0400", ANA, "Ignore Python's cache and the logs")
    r.put(speed="1.0")
    r.commit("2026-09-14T11:05:00-0400", ANA, "Raise the joint speed to 1.0 rad/s", "A move took 2.7 s, which is too slow.")


def branches(r: Repo) -> None:
    """Chapter 7: three branches that all begin at the same commit."""
    r.git("switch", "--quiet", "--create", "longer-link")
    r.put(link_2="0.30")
    r.commit("2026-09-15T09:30:00-0400", ANA, "Make link 2 longer: 0.30 m")
    r.put(speed="1.5")
    r.commit("2026-09-15T09:50:00-0400", ANA, "Raise the joint speed to 1.5 rad/s")
    r.git("switch", "--quiet", "--create", "stiffer-joints", "main")
    r.put(kp="60")
    r.commit("2026-09-15T10:10:00-0400", BEN, "Make the joints stiffer: kp 60")
    r.put(speed="0.8")
    r.commit("2026-09-15T10:30:00-0400", BEN, "Slow the joints down to 0.8 rad/s")
    r.git("switch", "--quiet", "--create", "faster-ik", "main")
    r.write("ik.py", IK_WITH_FIXED_LENGTHS)
    r.commit("2026-09-15T11:00:00-0400", BEN, "Solve the inverse kinematics in one step")
    r.git("switch", "--quiet", "main")
    r.git("merge", "--quiet", "longer-link")               # main only moves forward


def resolve(r: Repo) -> None:
    """Chapter 7: the merge with a conflict, and a person's decision: 0.8 rad/s."""
    try:
        r.git("merge", "--quiet", "stiffer-joints")
        raise SystemExit("this merge should have a conflict")
    except subprocess.CalledProcessError:
        pass
    r.git("checkout", "--quiet", "--theirs", "arm.yaml")   # Ben's file, with Ana's link: the merged file
    r.put(link_2="0.30")
    r.git("add", "arm.yaml")
    r.git("commit", "--quiet", "--no-edit", when="2026-09-16T10:00:00-0400")


def notes(r: Repo) -> None:
    """Chapter 7: Ben's two commits from before the merge, replayed on top of it."""
    r.git("switch", "--quiet", "--create", "notes", r.find("Raise the joint speed to 1.0 rad/s"))
    r.write("notes.md", "# Notes\n\nThe tool holds a pen.\n")
    r.commit("2026-09-16T09:00:00-0400", BEN, "Note what the tool holds")
    r.write("notes.md", "# Notes\n\nThe tool holds a pen.\nThe zero of joint 1 points to the window.\n")
    r.commit("2026-09-16T09:20:00-0400", BEN, "Note where joint 1 has its zero")
    r.git("rebase", "--quiet", "main", who=BEN, put_in="2026-09-16T11:00:00-0400")
    r.git("switch", "--quiet", "main")
    r.git("merge", "--quiet", "notes")


def page(r: Repo) -> None:
    """Chapter 8: Ana's page and license, pulled over Ben's notes before she could push them."""
    r.write("README.md", (PROJECT / "README.md").read_text(encoding="utf-8"))
    r.write("LICENSE", LICENSE)
    r.commit("2026-09-16T14:00:00-0400", ANA, "Add a page about the project, and a license",
             put_in="2026-09-16T14:10:00-0400")


def check(r: Repo) -> None:
    """Chapter 9: the test runs on every pull request."""
    r.write(".github/workflows/test.yml", (PROJECT / ".github/workflows/test.yml").read_text(encoding="utf-8"))
    r.commit("2026-09-17T09:00:00-0400", ANA, "Run the arm's test on every pull request")


def release(r: Repo) -> None:
    """Chapters 9 and 10: Ben's branch, repaired and merged, and the first release."""
    r.git("switch", "--quiet", "faster-ik")
    r.write("ik.py", IK_IN_ONE_STEP)
    r.commit("2026-09-17T14:00:00-0400", BEN, "Read the link lengths from arm.yaml")
    r.git("switch", "--quiet", "main")
    r.git("merge", "--quiet", "--no-ff", "-m", "Merge pull request #2 from faster-ik", "faster-ik",
          when="2026-09-17T14:20:00-0400")
    r.git("tag", "--annotate", "v1.0.0", "-m", "First release", when="2026-09-18T09:30:00-0400")


N, BAD = 100, 63                                           # commits after the release, and the number of the bad one
NOTES = ("Write down how to swap the tool", "Write down the arm's reach", "Explain where each joint has its zero",
         "Describe the emergency stop", "List the parts of a second arm", "Explain the wiring of the elbow",
         "Write down the order of the bench tests", "Note which cables wear out first",
         "Add a checklist for the first start", "Describe how the arm holds a pen", "Write down the screws of the base",
         "Explain the lights on the controller", "Note how long the motors stay cool",
         "Describe how to move the arm by hand", "Add the steps for a new target", "Write down who has the spare motor")
TUNING = (("kp", ("62", "64", "61", "58", "60", "63"), "Tune kp to {}"),
          ("kd", ("4.2", "4.5", "3.8", "4"), "Tune kd to {}"),
          ("speed", ("0.9", "1.0", "0.7", "0.8"), "Set the joint speed to {} rad/s"))


def hundred(r: Repo) -> None:
    """Chapter 11: a hundred commits after the release; number 63 brings a joint limit in the wrong unit."""
    text, tuned = r.read("notes.md"), [0, 0, 0]
    for i in range(1, N + 1):
        day, month = 21 + (i - 1) * 88 // N, 9                          # from 21 September to 17 December 2026
        for length in (30, 31, 30):
            if day > length:
                day, month = day - length, month + 1
        clock = f"{9 + (i * 5) % 8:02d}:{(i * 7) % 60:02d}:00"
        when = f"2026-{month:02d}-{day:02d}T{clock}{'-0400' if month < 11 else '-0500'}"
        if i == BAD:
            limit = '<joint name="q2" range="-2.6 2.6"/>'
            r.write("model.py", r.read("model.py").replace('<joint name="q2"/>', limit))
            words = "Add the elbow's limit from the URDF"
        elif i % 3 == 2:                                                # every third commit tunes a number
            k = i // 3 % 3
            name, values, words = TUNING[k]
            value = values[tuned[k] % len(values)]
            tuned[k] += 1
            r.put(**{name: value})
            words = words.format(value)
        else:
            more = "" if i <= 24 else ", again" if i <= 48 else ", in more detail" if i <= 72 else ", with a picture"
            words = NOTES[(i * 5) % len(NOTES)] + more
            text += f"\n## {words}\n\nEntry {i}.\n"
            r.write("notes.md", text)
        r.commit(when, BEN if i % 3 == 0 else ANA, words)


PARTS = (start, branches, resolve, notes, page, check, release, hundred)
STAGES = {"start": 1, "merge": 2, "pull": 6, "release": 7, "bisect": 8}      # how many of the parts each one has
NEXT = {"start": ("git log --oneline",),
        "merge": ("git merge stiffer-joints",),
        "pull": ("git merge faster-ik", "python test_arm.py"),
        "release": ("git log --oneline --graph --all",),
        "bisect": ("git bisect start", "git bisect bad", "git bisect good v1.0.0", "git bisect run python test_arm.py")}
VIDEO = {"start": ("b07e5f6", 3), "merge": ("3dce79e", 8), "pull": ("95c3cdc", 13), "release": ("c94b2ec", 15),
         "bisect": ("50cebd5", 115)}                                         # main in the video, and how many commits


def build(stage: str, folder: Path) -> Repo:
    r = Repo(folder)
    for part in PARTS[:STAGES[stage]]:
        part(r)
    return r


def beside_the_course() -> Path:
    """A place outside of every repository: the folder that holds the course's folder, or else where you are."""
    course = HERE.parents[2] if len(HERE.parents) > 3 else HERE
    return (course.parent if (course / "software").is_dir() else Path.cwd()) / "two-link-arm"


# ---------------------------------------------------------------- is it still what the video shows?
def compare(stage: str, folder: Path, simulate: bool) -> list[str]:
    """What is different from the video in this stage: nothing, one hopes."""
    r = build(stage, folder)
    name, n = VIDEO[stage]
    out = []

    def same(what: str, is_, was) -> None:
        if is_ != was:
            out.append(f"{stage}: {what} is {is_}, in the video {was}")

    def run(*line: str) -> tuple[int, str]:
        cp = subprocess.run(line, cwd=folder, capture_output=True, text=True,
                            env={**os.environ, **ALONE, "PYTHONDONTWRITEBYTECODE": "1"})
        return cp.returncode, cp.stdout + cp.stderr

    same("main", r.git("rev-parse", "HEAD")[:7], name)
    same("the number of commits", int(r.git("rev-list", "--count", "--all")), n)
    me = (*GIT, "-c", "user.name=You", "-c", "user.email=you@example.com")
    if stage == "merge":
        same("the end of the merge", run(*me, "merge", "stiffer-joints")[0], 1)
        same("the file in conflict", run(*GIT, "diff", "--name-only", "--diff-filter=U")[1].strip(), "arm.yaml")
    if stage == "pull":
        same("the end of the merge", run(*me, "merge", "--no-edit", "faster-ik")[0], 0)
    if simulate and stage in ("start", "pull", "release"):
        miss = "50.0" if stage == "pull" else "0.0"
        words = f"{'FAIL' if stage == 'pull' else 'PASS'} the tool stops {miss} mm from the target"
        same("the test's answer", run(sys.executable, "test_arm.py")[1].strip(), words)
    if simulate and stage == "bisect":
        for line in (("start",), ("bad",), ("good", "v1.0.0")):
            run(*GIT, "bisect", *line)
        code, said = run(*GIT, "bisect", "run", sys.executable, "test_arm.py")
        same("the end of the search", code, 0)
        # the commit that git has marked as bad in the end: its words for it differ between git's versions
        same("the first bad commit", int(r.git("rev-list", "--count", "v1.0.0..refs/bisect/bad")), BAD)
        same("the number of tests", said.count("mm from the target"), 7)
    return out


def check_all() -> int:
    simulate = importlib.util.find_spec("mujoco") is not None
    wrong = []
    with tempfile.TemporaryDirectory() as place:
        for stage in STAGES:
            new = compare(stage, Path(place) / stage, simulate)
            print(f"{stage:8} {'as in the video' if not new else 'different'}", flush=True)
            wrong += new
    print(*wrong, sep="\n", end="\n" if wrong else "")
    if not simulate:
        print("the simulated tests were left out: they need MuJoCo (pip install mujoco)")
    return 1 if wrong else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES, nargs="?")
    ap.add_argument("--into", type=Path, help="the new folder (default: two-link-arm, next to the course's folder)")
    ap.add_argument("--check", action="store_true", help="build all five and compare them with the video")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(check_all())
    if not a.stage:
        ap.error(f"which one? {', '.join(STAGES)}")
    into = (a.into or beside_the_course()).resolve()
    if into.exists():
        raise SystemExit(f"{into} exists already. Nothing was changed: move it away, or name another folder with --into")
    r = build(a.stage, into)
    print(f"{r.git('rev-list', '--count', '--all')} commits; main is at {r.git('rev-parse', '--short', 'main')}. Try:\n")
    print(f'cd "{into}"', *NEXT[a.stage], sep="\n")


if __name__ == "__main__":
    main()
