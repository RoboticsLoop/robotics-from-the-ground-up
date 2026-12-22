# 0.2 Anatomy of a Robot: Meet the Cast

*What is inside a robot arm, a vacuum robot and a quadrotor?*

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e02-anatomy-of-a-robot-meet-the-cast`.

## The code from the video

[`video_code.py`](video_code.py): a vacuum robot's loop, 20 times per second, with no map.

```python
import time

DT = 0.05                                  # s: 20 ticks per second

for k in range(n_ticks):
    bump, drop = robot.sense(world)        # SENSE
    v, w, event = robot.think(bump, drop)  # THINK
    robot.act(world, v, w, DT)             # ACT
    time.sleep(DT)                         # wait one tick
```

`python video_code.py` runs it and prints:

```
 11.00 s  cliff at x = 3.65 m, y = 0.60 m
 14.75 s  bump at x = 3.27 m, y = 0.18 m
 29.65 s  bump at x = 0.18 m, y = 2.73 m
 41.00 s  bump at x = 1.26 m, y = 0.18 m
...
587.55 s  bump at x = 3.58 m, y = 0.18 m
589.10 s  cliff at x = 3.65 m, y = 0.19 m
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `n_ticks = 1200` | one minute is enough to see it meet a wall, the sofa and the stairs |

[`video_code_encoder.py`](video_code_encoder.py): count an encoder's steps from its two signals, A and B. The video shows the three lines inside the loop, and draws the table as a picture, with the states in the order 00, 10, 11, 01.

```python
E = 0                       # both bits changed: it missed a state, an error
table = [[ 0, -1, +1,  E],  # last state 00, new state 00, 01, 10 or 11
         [+1,  0,  E, -1],  # 01
         [-1,  E,  0, +1],  # 10
         [ E, +1, -1,  0]]  # 11

count, last = 0, 0
for A, B in signals:        # on every change of A or B:
    new = 2 * A + B
    count += table[last][new]
    last = new
```

`python video_code_encoder.py` runs it and prints:

```
count = 5: 5 of 96 states per turn, so the shaft stands at 18.75 deg
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `forward = [(0, 1), (1, 1), (1, 0), (0, 0)]` | the other way around: the count goes down |
| `signals = forward * 24` | one whole turn of the disc: 96 counts, 360 degrees |

## Experiments

Two parts. First, the degrees of freedom of the series' cast, counted with Grubler's formula,
the directions they can move in at any instant, and how many of those their motors can push them in. Second, a vacuum robot with no map,
running its sense-think-act loop in a simulated room with a sofa and a stairwell.

| File | What it is |
|---|---|
| `robot_anatomy.py` | The robots and the simulated room, in standard-library Python. Every number in the episode comes from it. |
| `explore_dof.py` | Grubler's formula for any mechanism, compared with the cast. |
| `explore_vacuum.py` | The vacuum robot's path, the floor it has cleaned, and coverage over time. |

Grubler's formula (Lynch and Park, *Modern Robotics*, 2017, section 2.2):

```
dof = m (N - 1 - J) + (f_1 + f_2 + ... + f_J)
```

`m` is 3 for a mechanism that moves in a plane and 6 for one that moves in space, `N` counts
the links with the ground as one, `J` counts the joints, and `f_i` is the number of freedoms
joint `i` allows.

A wheel that can't slip sideways is a *nonholonomic* constraint. It takes away no degree of freedom
(a rover can still reach any place and face any way), but at any instant it takes away a direction to
move in, so it is counted apart. A robot is fully actuated when its motors can push it in every
direction that is left. The rover's two motors can: it drives forward and it turns, so it is fully
actuated, and nonholonomic. Some books compare its 2 motors with its 3 degrees of freedom instead,
and call it underactuated.

## Run them

The numbers of the episode:

| Command | What you get |
|---|---|
| `python robot_anatomy.py cast` | the cast: dof, directions it can move in, motors, actuation |
| `python robot_anatomy.py vacuum` | 10 simulated minutes: bumps, cliffs, coverage |
| `python robot_anatomy.py vacuum --no-cliff` | the cliff sensors are blind: watch it fall |
| `python robot_anatomy.py vacuum --no-cliff --start stairs` | the same, starting in front of the stairs |
| `python robot_anatomy.py vacuum --layout wide --seed 7 --minutes 30` | the first sensor layout: a fall |
| `python robot_anatomy.py vacuum --layout wide --runs 40 --minutes 30` | how often: 5 falls in 40 runs (slow) |
| `python robot_anatomy.py vacuum --runs 200 --minutes 30` | the final layout: none in 200 (slow) |
| `python robot_anatomy.py vacuum --realtime` | sleeps dt every tick, like the robot (10 real minutes, slow) |

The experiments, with sliders:

| Command | What you get |
|---|---|
| `python explore_dof.py` | the episode's numbers |
| `python explore_dof.py --plot` | the same, with its figure |
| `python explore_dof.py --sliders` | move the settings and watch the result change |
| `python explore_dof.py --tries` | the things to try below |
| `python explore_dof.py --help` | every setting, with its unit and default |
| `python explore_vacuum.py` | the episode's numbers |
| `python explore_vacuum.py --plot` | the same, with its figure |
| `python explore_vacuum.py --sliders` | move the settings and watch the result change |
| `python explore_vacuum.py --tries` | the things to try below |
| `python explore_vacuum.py --help` | every setting, with its unit and default |

## Things to try

**explore_dof.py**: Degrees of freedom: Grubler's formula

| Try | What to look for |
|---|---|
| `python explore_dof.py --robot custom --m 3 --N 4 --J 4` | a four-bar linkage: 3 (4 - 1 - 4) + 4 = 1, so one motor drives it |
| `python explore_dof.py --robot custom --m 3 --N 3 --J 3` | a triangle of three bars: 3 (3 - 1 - 3) + 3 = 0, a structure |
| `python explore_dof.py --robot custom --m 6 --N 2 --J 1 --f 3` | a ball joint holding one link in space: 6 (2 - 1 - 1) + 3 = 3 |
| `python explore_dof.py --robot rover` | 3 degrees of freedom, but its wheels can't slip sideways: 2 directions to move in, and 2 motors push it in both, so it is fully actuated, and nonholonomic |
| `python explore_dof.py --robot custom --m 3 --N 2 --J 0 --motors 3` | three wheels that roll in every direction: no constraint, 3 directions, 3 motors |
| `python explore_dof.py --robot octocopter` | eight rotors, but all of them push along its own up: 4 directions of its 6 |
| `python explore_dof.py --robot humanoid` | 36 degrees of freedom and 30 motors: the 6 of its torso, free in space, have no motor |

**explore_vacuum.py**: A vacuum robot with no map: bump and turn

| Try | What to look for |
|---|---|
| `python explore_vacuum.py --no-cliff --start stairs` | blind cliff sensors and a start facing the stairs: it drives off the edge |
| `python explore_vacuum.py --minutes 30` | the last few percent take the longest: random turns keep crossing floor already clean |
| `python explore_vacuum.py --layout wide --seed 7 --minutes 30` | the first sensor layout: a corner of the drop slips between two sensors, and the robot falls while turning |
| `python explore_vacuum.py --seed 2` | another seed: a different path, and about the same coverage |
