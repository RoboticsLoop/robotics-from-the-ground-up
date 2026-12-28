"""Robotics from the Ground Up - Episode 0.5, "Your Robotics Toolkit"
Check that your computer has what the series' code needs, and say how to add what is missing.

    python check_setup.py

It prints the version of Python and of every package the code uses. The base packages are needed by
every episode; the optional ones only by some seasons, and those episodes say so when one is missing.
Exit status 0 when the base is complete, 1 when something in it is missing.
"""

import importlib
import importlib.metadata as md
import shutil
import subprocess
import sys

BASE = [("numpy", "numpy", "arrays and linear algebra"),
        ("scipy", "scipy", "integration, optimization, signal processing"),
        ("sympy", "sympy", "symbolic math: derivatives and equations by hand, done by the computer"),
        ("matplotlib", "matplotlib", "figures and sliders"),
        ("rfgu", "rfgu", "the series' own shared code, in software/common")]
OPTIONAL = [("mujoco", "mujoco", "sim", "the physics simulator (Seasons 0, 3, 6, 8 and 15)"),
            ("cv2", "opencv-python", "vision", "images and cameras (Seasons 10 to 12)"),
            ("torch", "torch", "learning", "deep learning (Seasons 14 and 15)"),
            ("jupyterlab", "jupyterlab", "notebooks", "notebooks in the browser"),
            ("ipywidgets", "ipywidgets", "notebooks", "sliders in the notebooks")]


def version(module: str, dist: str) -> str | None:
    try:
        mod = importlib.import_module(module)
    except ImportError:
        return None
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return getattr(mod, "__version__", "installed")


def main() -> int:
    ok = sys.version_info >= (3, 10)
    print("Robotics from the Ground Up: your toolkit\n")
    print(f"  {'Python':12s} {sys.version.split()[0]:12s} {'ok' if ok else 'too old: the code needs 3.10 or newer'}")
    for module, dist, what in BASE:
        v = version(module, dist)
        ok &= v is not None
        state = "ok" if v else "MISSING: pip install -e software   (from the repository's folder)"
        print(f"  {module:12s} {v or '-':12s} {state}   {what}")
    print("\n  optional:")
    for module, dist, extra, what in OPTIONAL:
        v = version(module, dist)
        state = "ok" if v else f'not installed: pip install -e "software[{extra}]"'
        print(f"  {module:12s} {v or '-':12s} {state}   {what}")
    git = shutil.which("git")
    if git:
        out = subprocess.run([git, "--version"], capture_output=True, text=True)
        text = (out.stdout or out.stderr).strip().splitlines()
        if out.returncode == 0:
            print(f"\n  git: {text[0]}")
        else:
            print(f"\n  git: found at {git}, but it does not run: {text[0] if text else 'no message'}")
    else:
        print("\n  git: not found (you need it to clone the repository and keep it up to date)")
    print("\nthe base is complete" if ok else "\nsomething in the base is missing: see above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
