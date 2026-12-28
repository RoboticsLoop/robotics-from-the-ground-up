# common: the package rfgu

Code shared by the episodes. `pip install -e software` installs it; the checks find it here
without installing.

| Module | What it does |
|---|---|
| `rfgu.experiment` | `Experiment` and `Param`: every episode's script describes its experiment once and gets the command-line settings, the figure, the sliders, the things to try, the Jupyter calls and the test, all working the same way in every episode. |
| `rfgu.realtime` | `Clock`: keeps a loop in step with the clock, one pass per tick, as a robot's control loop must. |
| `rfgu.plotting` | The series' plot style: the same colour for the same role in every episode (the target in pink, the robot's state in green, measurements in blue, commands in orange, a model in grey), and `equal` / `equal_3d` for drawings in space at true scale. |
| `rfgu.robots` | The robots of the series, each as a URDF and as an MJCF file, with meshes, textures, collision shapes and masses (Ep 0.5): `load` gives MuJoCo's model of one, `path` says where a file is, for other programs. [Its page](rfgu/robots/README.md) says what the files hold. |
| `rfgu.lie` | Rotations and rigid-body transforms from Season 1: `skew`, `matexp3` / `matlog3` (Ep 1.11), Euler angles (Ep 1.10), quaternions and `slerp` (Ep 1.12), `transform` / `inv_T` (Ep 1.13), `adjoint` and twists (Ep 1.15), `matexp6` / `matlog6` (Ep 1.16). Conventions: twists as (omega, v), quaternions as (w, x, y, z). Checked against SciPy. |
| `rfgu.kinematics` | Arm kinematics from Season 2: Denavit-Hartenberg tables in both conventions (Ep 2.3), the UR5's screw axes from its published dimensions, `fkin_space` / `fkin_body` (Ep 2.4), `jacobian_space` / `jacobian_body` and the point Jacobian (Ep 2.6, 2.7), damped least squares and `ikin` (Ep 2.9), the planar arm's forward and inverse kinematics, and the `quintic` time scaling (Ep 2.13). Checked against the DH tables and finite differences. |
| `rfgu.dynamics` | Arm dynamics from Season 3: the integrators `rk4`, `sym_euler` and `leapfrog` (Ep 3.2, 3.6), spatial inertias of cylinders and boxes (Ep 3.3, 3.4), a `Chain` of links described by screw axes with `rnea` (Ep 3.8), `mass_matrix`, `forward_dynamics` (Ep 3.9) and `energy`, the closed-form two-link arm `Arm2R` (Ep 3.7), a UR5-like six-joint arm, and `mjcf` to write any chain for MuJoCo. Conventions: twists (omega, v), wrenches (m, f). Checked against MuJoCo. |

Later seasons add the code that many episodes reuse. Each function names the episode that
explains it. An episode whose subject is an algorithm has its own line-by-line copy of that
algorithm in `video_code.py`, the code the screen shows; the library copy is for the episodes that
only use it.

## An experiment's script

(The code from a video is never written like this: it is a plain file, `video_code.py`.)

```python
"""Robotics from the Ground Up - Episode 6.2, "..."
What the code shows, and the model in series notation."""

from rfgu import plotting as pl
from rfgu.experiment import Experiment, Param


def run(k_p, dt, t_end):          # the episode's code: returns what report() and plot() need
    ...


def report(r, p):                 # print the numbers the video shows; p holds the settings
    ...


def plot(fig, r, p):              # draw on fig, a Matplotlib figure (or part of one)
    ax = fig.add_subplot()
    ...


def verify(r, p):                 # optional: assert the default run's numbers, the ones on screen
    ...


EXPERIMENT = Experiment(
    "A title", run, report, plot, verify=verify,
    params=[Param("k_p", 1.0, 0.0, 30.0, "1/s", "feedback gain"),          # name, default, range, unit, help
            Param("method", "rk4", choices=["euler", "rk4"], help="integrator")],
    tries=[("--k_p 20", "what to look for")])

if __name__ == "__main__":
    EXPERIMENT.main()
```

A `Param` with a range becomes a slider; one with `choices` becomes radio buttons; a `bool`
becomes a check box and a `--name / --no-name` flag. `needs=("mujoco",)` makes a script that
needs an optional package say how to install it instead of failing. `realtime=True` adds the
`--realtime` flag to a script whose loop stands for a robot's.
