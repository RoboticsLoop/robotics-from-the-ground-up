# 0.9 If AI Can Drive the Robot, Why Learn the Fundamentals?

*Models now control robots end to end, from camera pixels to motor commands. What is left for us to understand?*

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e09-if-ai-can-drive-the-robot-why-learn-the-fundamentals`.

## The code from the video

[`video_code.py`](video_code.py): a network that learned on one pendulum drives another, thanks to one line.

```python
from pathlib import Path
from time import sleep

import numpy as np

W1, b1, W2, b2, W3, b3 = np.load(Path(__file__).with_name("policy.npz")).values()


def policy_A(theta, omega):                 # learned on pendulum A: 17,153 numbers
    x = np.array([np.sin(theta), np.cos(theta), omega / 5.0])
    return 2.0 * (np.tanh(np.tanh(x @ W1 + b1) @ W2 + b2) @ W3 + b3)[0]


m_A, L_A = 1.0, 0.5                         # pendulum A [kg], [m]
m, L, b, g = 2.0, 1.0, 0.113, 9.81          # pendulum B, its friction [N m s/rad]
tau_max, dt = 8.0, 0.01                     # B's weak motor [N m], one tick [s]
theta, omega = 0.01, 0.0                    # hanging down, almost still

for k in range(800):
    ask = (m * L) / (m_A * L_A) * policy_A(theta, omega * np.sqrt(L / L_A))
    tau = np.clip(ask, -tau_max, tau_max)
    omega += (tau - b * omega - m * g * L * np.sin(theta)) / (m * L**2) * dt
    theta += omega * dt
    sleep(dt)                               # wait one tick
```

`python video_code.py` runs it and prints:

```
 0.5 s     12.6 deg
 1.0 s     42.0 deg
 1.5 s     16.3 deg
 2.0 s    -78.8 deg
...
 7.5 s    180.0 deg
 8.0 s    180.0 deg
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `ask = policy_A(theta, omega)` | the network without the line: the ball never comes up |
| `m, L, b, g = 3.0, 2.0, 0.48, 9.81 and tau_max, dt = 24.0, 0.01` | a pendulum of 2 m: the same line brings it up, too |
| `m, L, b, g = 2.0, 1.0, 2.26, 9.81` | twenty times the friction: now the motor is too weak, and the line can't help |

## Experiments

A small network learns from one hour of demonstrations to swing up a pendulum with a weak motor. On that pendulum it works every
time. On one that is twice as long and twice as heavy it never does, until one line of physics translates between the two: that's
the code above. The experiments take it further.

| File | What it shows |
|---|---|
| `one_line_of_physics.py` | The network on two pendulums, 400 random starts each, alone and with the line. Change the mass, the length, the motor or the friction of the second one. |
| `demonstrations.py` | How the network learned: the teacher's hour, the pushes that make it correct mistakes, and the training itself, in NumPy. |
| `where_it_stops.py` | The map of friction and motor, both without units: where the network's skill carries over, where new data would help, and where no policy can bring the ball up. |
| `two_objectives.py` | The same pendulum twice: up in the shortest time, and with the least heat in the motor. |
| `find_the_fault.py` | The robot fails, and ten seconds of its log say why: the equation of motion separates a weak motor from a turned sensor. |
| `shortcut.py` | A robot that should reach for a cup learns to follow the bowl beside it, because the camera sees the bowl better. |
| `stopping_distance.py` | One rule between a network and the wheels: never faster than you can stop. |
| `what_a_demo_proves.py` | Ten out of ten, and what you know then; how many trials it takes to tell two policies apart; long tasks. |
| `van_of_1988.py` | A small version of the network that steered a van in 1988: 30 x 32 pixels, 29 hidden neurons, 1,200 drawn roads. |

`policy.npz` holds the trained network, 17,153 numbers. `demonstrations.py` trains one like it from nothing in a few seconds.

The two groups without units come from the pendulum's equation, `m L^2 θ'' = τ - m g L sin θ - b θ'`. Divide it by `m g L`, and
count the time in units of `sqrt(L / g)`:

    θ'' = u - sin θ - β θ'        u = τ / (m g L)        β = b / (m L sqrt(g L))

Two pendulums with the same β, and motors with the same largest u, obey the same equation. So a policy for one of them, A, drives
the other one, B:

    π_B(θ, θ') = (m_B L_B) / (m_A L_A) * π_A(θ, θ' * sqrt(L_B / L_A))

## Run them

| Command | What you get |
|---|---|
| `python demonstrations.py` | the episode's numbers |
| `python demonstrations.py --plot` | the same, with its figure |
| `python demonstrations.py --sliders` | move the settings and watch the result change |
| `python demonstrations.py --tries` | the things to try below |
| `python demonstrations.py --help` | every setting, with its unit and default |
| `python find_the_fault.py` | the episode's numbers |
| `python find_the_fault.py --plot` | the same, with its figure |
| `python find_the_fault.py --sliders` | move the settings and watch the result change |
| `python find_the_fault.py --tries` | the things to try below |
| `python find_the_fault.py --help` | every setting, with its unit and default |
| `python one_line_of_physics.py` | the episode's numbers |
| `python one_line_of_physics.py --plot` | the same, with its figure |
| `python one_line_of_physics.py --sliders` | move the settings and watch the result change |
| `python one_line_of_physics.py --tries` | the things to try below |
| `python one_line_of_physics.py --help` | every setting, with its unit and default |
| `python shortcut.py` | the episode's numbers |
| `python shortcut.py --plot` | the same, with its figure |
| `python shortcut.py --sliders` | move the settings and watch the result change |
| `python shortcut.py --tries` | the things to try below |
| `python shortcut.py --help` | every setting, with its unit and default |
| `python stopping_distance.py` | the episode's numbers |
| `python stopping_distance.py --plot` | the same, with its figure |
| `python stopping_distance.py --sliders` | move the settings and watch the result change |
| `python stopping_distance.py --tries` | the things to try below |
| `python stopping_distance.py --help` | every setting, with its unit and default |
| `python two_objectives.py` | the episode's numbers |
| `python two_objectives.py --plot` | the same, with its figure |
| `python two_objectives.py --sliders` | move the settings and watch the result change |
| `python two_objectives.py --tries` | the things to try below |
| `python two_objectives.py --help` | every setting, with its unit and default |
| `python van_of_1988.py` | the episode's numbers |
| `python van_of_1988.py --plot` | the same, with its figure |
| `python van_of_1988.py --sliders` | move the settings and watch the result change |
| `python van_of_1988.py --tries` | the things to try below |
| `python van_of_1988.py --help` | every setting, with its unit and default |
| `python what_a_demo_proves.py` | the episode's numbers |
| `python what_a_demo_proves.py --plot` | the same, with its figure |
| `python what_a_demo_proves.py --sliders` | move the settings and watch the result change |
| `python what_a_demo_proves.py --tries` | the things to try below |
| `python what_a_demo_proves.py --help` | every setting, with its unit and default |
| `python where_it_stops.py` | the episode's numbers |
| `python where_it_stops.py --plot` | the same, with its figure |
| `python where_it_stops.py --sliders` | move the settings and watch the result change |
| `python where_it_stops.py --tries` | the things to try below |
| `python where_it_stops.py --help` | every setting, with its unit and default |

## Things to try

**demonstrations.py**: Learning from demonstrations

| Try | What to look for |
|---|---|
| `python demonstrations.py --push 0` | nobody pushes the ball: the network's error is even smaller, and yet no ball stays up, because nobody showed how to correct a mistake |
| `python demonstrations.py --push 1` | small pushes are enough |
| `python demonstrations.py --hours 0.25` | a quarter of the examples, and so a quarter of the training: no ball stays up |
| `python demonstrations.py --hours 0.25 --epochs 20` | the same quarter of an hour, gone through more often: every ball stays up |

**find_the_fault.py**: Find the fault

| Try | What to look for |
|---|---|
| `python find_the_fault.py --motor 1 --offset 10` | the motor is fine, but the angle sensor is turned: the same failure, another cause |
| `python find_the_fault.py --motor 1` | nothing is broken: the fit says so, too |
| `python find_the_fault.py --noise 0.1` | twenty times the noise: the log looks useless, and the fit still finds the fault |
| `python find_the_fault.py --seconds 3` | three seconds of log are enough |

**one_line_of_physics.py**: One line of physics

| Try | What to look for |
|---|---|
| `python one_line_of_physics.py --m 1 --L 0.6` | ten centimeters longer: the network manages without the line |
| `python one_line_of_physics.py --m 1 --L 0.7` | twenty: on its own it fails two times out of three |
| `python one_line_of_physics.py --m 3 --L 2` | four times as long: never without the line, always with it |
| `python one_line_of_physics.py --motor 0.7` | a motor that is weaker for its load: no longer the same robot, and the line still works |
| `python one_line_of_physics.py --friction 20` | twenty times the friction: the two robots are no longer the same, and the line can't help |

**shortcut.py**: A shortcut

| Try | What to look for |
|---|---|
| `python shortcut.py --n 20000` | ten times more of the same data: the same shortcut |
| `python shortcut.py --wander 5` | the bowl stands a little differently every time: now the hand follows it by 4 cm, not by 28 |
| `python shortcut.py --noise_cup 0.5` | the camera sees both equally well: the hand trusts each of them half |

**stopping_distance.py**: Never faster than you can stop

| Try | What to look for |
|---|---|
| `python stopping_distance.py --brake 0.6` | a worn brake: the rule is only as good as the number in it |
| `python stopping_distance.py --T 0.5` | only two decisions a second: the rule has to be more careful |
| `python stopping_distance.py --a 6` | better brakes: the network may drive faster for longer |

**two_objectives.py**: Two objectives

| Try | What to look for |
|---|---|
| `python two_objectives.py --limit 5` | half the time: 1.8 times the heat |
| `python two_objectives.py --limit 15` | more time: still cooler, but every second helps less |
| `python two_objectives.py --tau_max 4` | a motor twice as strong: up in 1.2 s, with more than twice the heat |

**van_of_1988.py**: A road follower of 1988, rebuilt

| Try | What to look for |
|---|---|
| `python van_of_1988.py --pictures 100` | a hundred pictures instead of 1,200: it still follows the road, less exactly |
| `python van_of_1988.py --epochs 3` | three rounds of training instead of forty: it steers a little less exactly, and it stays on the road |

**what_a_demo_proves.py**: What a demo proves

| Try | What to look for |
|---|---|
| `python what_a_demo_proves.py --k 3 --n 3` | three out of three: the limit is only 37% |
| `python what_a_demo_proves.py --trials 200` | four times as many trials: the difference shows three times out of four |
| `python what_a_demo_proves.py --p_a 0.5 --trials 20` | a big difference needs few trials |
| `python what_a_demo_proves.py --q 0.99 --steps 50` | fifty steps in a row need each step to work 99 times out of 100, for 60% |

**where_it_stops.py**: Where the line stops

| Try | What to look for |
|---|---|
| `python where_it_stops.py --friction 1 --motor 0.1` | a very weak motor, but little friction: it only needs more swings, and so more time |
| `python where_it_stops.py --friction 20 --motor 1.9` | a stronger motor for the same friction: now a better policy could do it, so new data is worth the work |

## Check yourself

1. A robot succeeds 10 times out of 10. What can you claim?
2. A new robot is twice as long and twice as heavy. Which two numbers do you change before you collect new data?
3. A camera sees a cup. Where is the cup for the robot?

<details>
<summary>Answers</summary>

1. With 95% confidence, that its true success rate is above `0.05^(1/10) = 74.1%`. Run `python what_a_demo_proves.py`.
2. The speed that enters the policy, times `sqrt(2)`, and the torque that leaves it, times 4. That works if the friction and the
   motor are the same for their size: compare β and the largest u first.
3. Not where it is in the picture: the robot needs the cup's position in its own coordinates, and so the pose of the camera on the
   robot. That's where Season 1 starts.

</details>

## Read more

- Edgar Buckingham, [On Physically Similar Systems](https://doi.org/10.1103/physrev.4.345), 1914: quantities without units
- Alexandre Girard, [Dimensionless Policies Based on the Buckingham π Theorem](https://doi.org/10.3390/math12050709), 2024: moving
  controllers between robots of different size
- Dean Pomerleau, [ALVINN: An Autonomous Land Vehicle in a Neural Network](https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html), 1988
- Robert Geirhos and others, [Shortcut learning in deep neural networks](https://doi.org/10.1038/s42256-020-00257-z), 2020
- Hadas Kress-Gazit and others, [Robot Learning as an Empirical Science](https://arxiv.org/abs/2409.09491), 2024: how to test a policy
- Richard Sutton, [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html), 2019: the other side
