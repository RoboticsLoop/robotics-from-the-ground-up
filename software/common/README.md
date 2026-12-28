# common: the package rfgu

Code shared by the episodes. `pip install -e software` installs it; the checks find it here
without installing.

| Module | What it does |
|---|---|
| `rfgu.experiment` | `Experiment` and `Param`: every episode's script describes its experiment once and gets the command-line settings, the figure, the sliders, the things to try, the Jupyter calls and the test, all working the same way in every episode. |
| `rfgu.realtime` | `Clock`: keeps a loop in step with the clock, one pass per tick, as a robot's control loop must. |
| `rfgu.plotting` | The series' plot style: the same colour for the same role in every episode (the target in pink, the robot's state in green, measurements in blue, commands in orange, a model in grey), and `equal` / `equal_3d` for drawings in space at true scale. |
| `rfgu.robots` | The robots of the series, each as a URDF and as an MJCF file, with meshes, textures, collision shapes and masses (Ep 0.5): `load` gives MuJoCo's model of one, `path` says where a file is, for other programs. [Its page](rfgu/robots/README.md) says what the files hold. |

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
