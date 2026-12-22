# 0.3 Models, Approximations and Error

*If every model is wrong, how can engineers trust them?*

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e03-models-approximations-and-error`.

## The code from the video

[`video_code.py`](video_code.py): a pendulum and its small-angle model drift apart.

```python
from math import pi, sin

g, L, dt = 9.81, 1.0, 0.001          # [m/s^2], [m], [s]
theta = theta_m = 60 * pi / 180      # let go at this angle
w = w_m = 0.0                        # at rest

for k in range(4000):
    w += -(g / L) * sin(theta) * dt  # REALITY: sin(theta)
    theta += w * dt
    w_m += -(g / L) * theta_m * dt   # MODEL: just theta
    theta_m += w_m * dt
```

`python video_code.py` runs it and prints:

```
0.5 s   real    6.8 deg   model    0.2 deg
1.0 s   real  -58.6 deg   model  -60.0 deg
1.5 s   real  -20.1 deg   model   -0.8 deg
2.0 s   real   54.4 deg   model   60.0 deg
2.5 s   real   32.2 deg   model    1.3 deg
3.0 s   real  -47.5 deg   model  -60.0 deg
3.5 s   real  -42.7 deg   model   -1.9 deg
4.0 s   real   38.3 deg   model   60.0 deg
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `theta = theta_m = 10 * pi / 180` | a small swing: the two stay within half a degree |
| `theta = theta_m = 120 * pi / 180` | a large one: they soon have nothing in common |
| `L = 4.0` | four times as long: both swing at half the speed, and drift apart later |

[`video_code_torque.py`](video_code_torque.py): its worked task as a program, the torque that holds 1 kg at 0.5 m and what a real motor needs. The video shows it as a formula and a chart, with the same numbers.

```python
m, r, g = 1.0, 0.5, 9.81                    # [kg], [m], [m/s^2]
m_arm, alpha = 0.3, 5.0                     # the arm [kg], its acceleration [rad/s^2]

hold = m * g * r                            # the first model: hold the mass still
tau = hold + m_arm * g * r / 2              # but the arm has a weight of its own,
tau = tau + (m + m_arm / 3) * r**2 * alpha  # it must also accelerate,
tau = tau / 0.7                             # the gears lose torque,
tau = tau * 1.5                             # and models are wrong: a safety factor
```

`python video_code_torque.py` runs it and prints:

```
to hold it: 4.91 N m; what to ask of the motor and its gearbox: 15.0 N m, 3.1 times as much
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `r = 1.0` | twice the distance: twice the torque to hold it, and more than twice to move it |
| `m_arm = 1.0` | an arm as heavy as its load |
| `alpha = 0.0` | no hurry: the arm only has to hold still |

## Experiments

A model is trusted inside its range of validity. Three experiments show what that means: a pendulum
whose simple model drifts away from the measurements as the swing grows; the worked task, the torque
needed to hold 1 kg at 0.5 m, with the reasons a real motor needs more; and the same arm with a model
that forgets its weight, and a feedback loop that corrects it.

| File | What it shows |
|---|---|
| `pendulum_model.py` | The simple model `theta_m'' = -(g/L) theta_m` against measurements from the full equation `theta'' = -(g/L) sin(theta)` with friction, an encoder's noise and its offset: the error of `sin(theta) = theta`, how much longer a swing really takes, the range of validity for the error you accept, and whether what is left over looks like noise. |
| `holding_torque.py` | The worked task: `tau = m g r = 1 * 9.81 * 0.5 = 4.905 N m`, then the arm's weight, acceleration, gearbox losses and a safety factor, one at a time. |
| `wrong_model_feedback.py` | The arm has to stay level, and its model forgets the arm's own weight: where it comes to rest with the model alone, with feedback alone, and with both. |

Units and dimensional analysis: from a mass `m` [kg], a length `L` [m] and the acceleration `g`
[m/s^2], the only time you can make is `sqrt(L/g)`. So the period of a pendulum is `sqrt(L/g)` times a
number that can only depend on the amplitude, because an angle has no unit: four times the length is
twice the period, the mass doesn't matter, and the simple model's error is the same for any length.

Measurement error: noise shrinks when you average `N` readings, by `sqrt(N)`. An offset doesn't
shrink at all; only a calibration removes it.

## Run them

| Command | What you get |
|---|---|
| `python holding_torque.py` | the episode's numbers |
| `python holding_torque.py --plot` | the same, with its figure |
| `python holding_torque.py --sliders` | move the settings and watch the result change |
| `python holding_torque.py --tries` | the things to try below |
| `python holding_torque.py --help` | every setting, with its unit and default |
| `python pendulum_model.py` | the episode's numbers |
| `python pendulum_model.py --plot` | the same, with its figure |
| `python pendulum_model.py --sliders` | move the settings and watch the result change |
| `python pendulum_model.py --tries` | the things to try below |
| `python pendulum_model.py --help` | every setting, with its unit and default |
| `python wrong_model_feedback.py` | the episode's numbers |
| `python wrong_model_feedback.py --plot` | the same, with its figure |
| `python wrong_model_feedback.py --sliders` | move the settings and watch the result change |
| `python wrong_model_feedback.py --tries` | the things to try below |
| `python wrong_model_feedback.py --help` | every setting, with its unit and default |

## Things to try

**holding_torque.py**: Holding a kilogram at half a metre

| Try | What to look for |
|---|---|
| `python holding_torque.py --m_arm 0 --alpha 0 --eta 1 --safety 1` | the first model alone: 4.905 N m, and every reason removed |
| `python holding_torque.py --phi 60` | the arm raised 60 deg: half the torque, since cos 60 deg = 0.5 |
| `python holding_torque.py --alpha 20` | a fast arm: accelerating the load can need more torque than holding it |
| `python holding_torque.py --r 1` | twice the distance: twice the holding torque, but four times the inertia |
| `python holding_torque.py --n 20` | a smaller gear ratio: the motor shaft needs five times more torque than with 100:1 |

**pendulum_model.py**: A model is a tool with a range of validity

| Try | What to look for |
|---|---|
| `python pendulum_model.py --theta0 10` | a small swing: it takes 0.2 % longer than the model says, and the residual is just noise |
| `python pendulum_model.py --theta0 30` | 1.7 % longer, and the residual already has a pattern |
| `python pendulum_model.py --theta0 120` | a big swing: it really takes 37 % longer, and the model is soon out of step |
| `python pendulum_model.py --L 0.25` | a quarter of the length: the period halves, but the model is off by the same 7.3 % |
| `python pendulum_model.py --g 1.62` | on the Moon: the model's swing takes 4.9 s instead of 2.0 s |
| `python pendulum_model.py --theta0 30 --noise 5` | a noisy encoder hides the model's error: the residual looks like noise again |
| `python pendulum_model.py --N 10000` | a hundred times more readings: ten times less noise in the average, and the same offset |
| `python pendulum_model.py --tol 5` | accept 5 % of error, and the simple model is good enough up to 50 deg |

**wrong_model_feedback.py**: A wrong model, and a loop that corrects it

| Try | What to look for |
|---|---|
| `python wrong_model_feedback.py --m_arm 0` | the model is right: alone it keeps the arm level, while feedback alone still sinks 7 deg, because it only pushes when there is an error |
| `python wrong_model_feedback.py --m_arm 1` | an arm as heavy as its load, and a model that doesn't know it: 48 deg low; with feedback, 3.5 |
| `python wrong_model_feedback.py --k_p 400` | ten times the gain: feedback alone is only 0.8 deg low, but the arm swings before it settles |
| `python wrong_model_feedback.py --k_p 10` | a weak loop: alone it is 28 deg low, and with the model's help 4 deg |
