# 0.5 Your Robotics Toolkit

*What do you need on your computer to follow the series?*

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e05-your-robotics-toolkit`.

## The code from the video

[`video_code.py`](video_code.py): the first simulation of the course, a pendulum in MuJoCo.

```python
import mujoco

XML = """
<mujoco>
  <option timestep="0.002" integrator="RK4"/>
  <worldbody>
    <body>
      <joint type="hinge" axis="0 1 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0  0 0 -0.5" size="0.008" density="0"/>
      <geom type="sphere" pos="0 0 -0.5" size="0.03" mass="1"/>
    </body>
  </worldbody>
</mujoco>"""

model = mujoco.MjModel.from_xml_string(XML)  # the robot, from its description
data = mujoco.MjData(model)                  # its state: angles, speeds, forces
data.qpos[0] = 0.52                          # let go at 0.52 rad, about 30 deg

for k in range(2500):                        # 5 s, in steps of 2 ms
    mujoco.mj_step(model, data)
```

`python video_code.py` runs it and prints:

```
0.5 s    -16.5 deg
1.0 s    -10.3 deg
1.5 s     27.2 deg
2.0 s    -20.7 deg
2.5 s     -2.9 deg
3.0 s     23.1 deg
3.5 s    -23.3 deg
4.0 s      4.1 deg
4.5 s     17.8 deg
5.0 s    -24.0 deg
```

Needs mujoco: `pip install -e "software[sim]"` (see `software/README.md`).

Change it in the file and run it again:

| Change | What happens |
|---|---|
| change damping="0.02" to damping="0" | no friction: the pendulum swings for ever |
| change the two -0.5 to -2 | four times as long: it swings at half the speed |

[`video_code_energy.py`](video_code_energy.py): a pendulum without friction, and two lines whose order decides whether it keeps its energy.

```python
from math import radians, sin

g, L, dt = 9.81, 0.5, 0.02         # [m/s^2], [m], steps of 20 ms [s]
theta, omega = radians(30), 0.0    # let go at 30 degrees, no friction

for k in range(600):               # 12 s
    alpha = -g / L * sin(theta)    # the acceleration
    omega += alpha * dt            # the new speed
    theta += omega * dt            # the new angle
```

`python video_code_energy.py` runs it and prints:

```
 2 s    -23.6 deg   1.04 times the energy of the start
 4 s      5.5 deg   1.02 times the energy of the start
 6 s     15.3 deg   0.96 times the energy of the start
 8 s    -28.5 deg   0.98 times the energy of the start
10 s     27.8 deg   1.03 times the energy of the start
12 s    -13.6 deg   1.04 times the energy of the start
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| swap the last two lines of the loop | energy from nowhere: within 5 s it swings to 69 degrees, and after 10 s it goes over the top |
| `dt = 0.002 and range(6000)` | steps ten times smaller: the energy wobbles ten times less |

[`video_code_swing.py`](video_code_swing.py): four cells of a notebook, a library in each, and one question: how long does a full swing of a pendulum take? Paste them into Jupyter one by one, or run the file: it goes on when you close the figure.

```python
# Cell 1, SymPy: the equation of motion, from the energy
import sympy as sp

t, m, g, L = sp.symbols("t m g L", positive=True)
theta = sp.Function("theta")(t)
v = L * theta.diff(t)
E = m * v**2 / 2 - m * g * L * sp.cos(theta)
sp.solve(E.diff(t), theta.diff(t, 2))[0]


# Cell 2, NumPy: 179 pendulums, let go at 1, 2, ... 179 degrees
import numpy as np

g, L, dt = 9.81, 0.5, 0.0001
start = np.radians(np.arange(1, 180))
theta, omega = start.copy(), np.zeros(179)
T, down = np.zeros(179), np.ones(179, bool)

for k in range(15000):
    omega -= g / L * np.sin(theta) * dt
    theta += omega * dt
    down &= theta > 0       # still on its first way down?
    T[down] += 4 * dt       # a full swing: four times that


# Cell 3, Matplotlib: the time of a swing against the angle
import matplotlib.pyplot as plt

plt.style.use("dark_background")
plt.plot(np.degrees(start), T)
plt.xlabel("let go at [deg]")
plt.ylabel("one full swing [s]")
plt.show()


# Cell 4, SciPy: the exact formula has an elliptic integral
from scipy.special import ellipk

exact = 4 * np.sqrt(L / g) * ellipk(np.sin(start / 2)**2)
error = 100 * np.abs(T / exact - 1).max()
print(f"largest error: {error:.2f} %")
```

`python video_code_swing.py` runs it and prints:

```
theta'' = -g*sin(theta(t))/L
largest error: 0.04 %
let go at  10 deg: 1.421 s, 1.00 times a small swing
let go at  90 deg: 1.674 s, 1.18 times a small swing
let go at 179 deg: 5.533 s, 3.90 times a small swing
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `dt = 0.001 and range(1500)` | steps ten times as long: the error is ten times as large |
| `L = 2.0 and range(30000)` | four times the length: every swing takes twice the time |

## Experiments

Python 3 with NumPy, SciPy, SymPy and Matplotlib, the MuJoCo physics simulator, Jupyter if you
like notebooks, and git to get this repository and keep it up to date. The setup steps are in
[`software/README.md`](../../README.md). This folder checks the result and runs the first
simulation of the series.

| File | What it does |
|---|---|
| `check_setup.py` | Prints the version of Python and of every package the code uses, and how to add what is missing. |
| `hello_robot.py` | The "hello, robot" pendulum, simulated twice: in MuJoCo, from a description of the body, and in NumPy, from its equation of motion. If both agree, that is a good sign for both, though not a proof. |
| `hello_robot_viewer.py` | The same pendulum in MuJoCo's own window, where you can push it with the mouse. The robot comes from its MJCF file. |

The robots of the series, each as a URDF and as an MJCF file, are in
[`software/common/rfgu/robots`](../../common/rfgu/robots/README.md), with their meshes, textures, collision shapes and masses.

The pendulum's equation of motion:

```
I theta'' = -m g L sin(theta) - b theta'        I = m L^2 + (2/5) m r_b^2
```

## Run them

| Command | What you get |
|---|---|
| `python check_setup.py` | what is installed, and what is missing |
| `python hello_robot_viewer.py` | MuJoCo's window: push the pendulum with the mouse (window) |

| Command | What you get |
|---|---|
| `python hello_robot.py` | the episode's numbers |
| `python hello_robot.py --plot` | the same, with its figure |
| `python hello_robot.py --sliders` | move the settings and watch the result change |
| `python hello_robot.py --tries` | the things to try below |
| `python hello_robot.py --help` | every setting, with its unit and default |

## Things to try

| Try | What to look for |
|---|---|
| `python hello_robot.py --b 0` | no damping: the energy stays constant, a check on both integrators |
| `python hello_robot.py --b 0.5` | heavy damping: the swing dies out in a few seconds |
| `python hello_robot.py --theta0 170` | released near the top: a long, slow first swing |
| `python hello_robot.py --integrator Euler` | MuJoCo's default integrator: at this small step it still agrees to a fraction of a degree |
| `python hello_robot.py --integrator Euler --dt 0.02` | a coarse step with Euler: the two simulations drift more than a degree apart |
| `python hello_robot.py --L 2 --t_end 10` | four times the length: twice the period |
