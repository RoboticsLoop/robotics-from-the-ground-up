# 0.7 Robot Simulators: From CAD Files to Digital Twins

*How can you test a robot before it exists, and when can you believe the result?*

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e07-robot-simulators-from-cad-files-to-digital-twins`.

## The code from the video

[`video_code.py`](video_code.py): Algorithm simulate: the robot's own loop around a simulated world.

```python
from time import perf_counter, sleep

import mujoco
import numpy as np

ROD = """
<mujoco>
  <worldbody>
    <body>
      <joint name="hinge" axis="0 1 0" damping="0.02"/>
      <inertial pos="0 0 -0.25" mass="1" diaginertia="0.020833 0.020833 0.0001"/>
    </body>
  </worldbody>
  <actuator><motor joint="hinge"/></actuator>
  <sensor><jointpos joint="hinge"/></sensor>
</mujoco>"""

x_d, K_p, K_d = 1.0, 8.0, 1.0        # goal [rad], gains
dt, n, t_f = 0.02, 4, 2.0            # control period [s], steps in it, end [s]
hardware = False                     # real hardware in the loop?

model = mujoco.MjModel.from_xml_string(ROD)   # build the model from the files
model.opt.timestep = dt / n                   # h, the physics step
data = mujoco.MjData(model)                   # x: angle and speed
rng = np.random.default_rng(1)                # the seed: every run alike
y_old, log, start = 0.0, [], perf_counter()

while data.time < t_f - 1e-9:
    y = data.sensordata[0] + rng.normal(0, 0.002)          # SENSE
    u = K_p * (x_d - y) - K_d * (y - y_old) / dt + 2.45 * np.sin(y)  # THINK
    y_old, data.ctrl[0] = y, u
    for i in range(n):
        mujoco.mj_step(model, data)                        # ACT
    log.append((data.time, y, u, data.qpos[0]))
    if hardware:
        sleep(max(0, start + data.time - perf_counter()))  # real time
```

`python video_code.py` runs it and prints:

```
 0.02 s   y =  0.0007 rad   u =  7.962 N m   x =  0.0238 rad
 0.04 s   y =  0.0159 rad   u =  7.149 N m   x =  0.0828 rad
 0.06 s   y =  0.0656 rad   u =  5.152 N m   x =  0.1689 rad
 0.20 s   y =  0.7544 rad   u = -0.697 N m   x =  0.8459 rad
 0.50 s   y =  1.0249 rad   u =  2.641 N m   x =  1.0229 rad
 0.80 s   y =  0.9969 rad   u =  2.028 N m   x =  0.9974 rad
 1.10 s   y =  1.0012 rad   u =  1.919 N m   x =  0.9994 rad
 1.40 s   y =  1.0005 rad   u =  1.875 N m   x =  1.0003 rad
 1.70 s   y =  1.0025 rad   u =  1.798 N m   x =  1.0008 rad
 2.00 s   y =  1.0013 rad   u =  1.866 N m   x =  1.0009 rad
as fast as it can | seconds on the wall clock: 0.0
```

Needs mujoco: `pip install -e "software[sim]"` (see `software/README.md`).

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `hardware = True` | the same numbers, now in 2 s on the wall clock |
| `K_d = 0.0` | the controller no longer slows it down: it swings past the goal, wider each time |
| `dt = 0.1` | the controller looks only 10 times a second: the rod swings ever wilder |

## Experiments

Each script repeats one experiment of the video and prints its numbers. With `--check` it compares them with a formula,
or with a second way to get them, wherever there is one.

**What the files say, and what a slip in them does**

`four_files.py`: the same elbow in URDF, SDF, MJCF and OpenUSD, and what a slip of the pen does in each.

`cup_units.py`: a mesh has no units, and a simulator that guesses the mass of a hollow part can be far off.

`one_file_two_answers.py`: one URDF swings with two periods, and the ratio tells which inertia each simulator used.

**What can touch**

`ball_in_cup.py`: a ball falls into a cup, and stops on a lid that nobody drew.

`broad_phase.py`: five envelopes around an arm's forearm, and how sweep and prune finds the pairs that may touch.

`closest_points.py`: the distance between two convex shapes (GJK), and why a hollow shape has dead ends for that search.

`quickhull.py`: from a mesh to its convex hull, step by step, compared with the program that MuJoCo uses.

**Cars, and other robots**

`road_test.py`: a road in OpenDRIVE and a story in OpenSCENARIO, read and played without a simulator, with a verdict.

`cut_in_map.py`: the same story 2,501 times, and the line between the tests that pass and the ones that fail.

`wet_brakes.py`: brakes on a wet road, with a computer that lets go in time, and without.

`drone_two_meters.py`: a drone leans to fly two meters, and how much faster its propellers turn on Mars.

`under_water.py`: a ball under water starts more slowly than its mass says, because it moves water, too.

`soft_finger.py`: a finger without joints bends when it is filled with air, calculated with finite elements.

`factory_layout.py`: where should the robot stand, so that a part takes the least time?

**Simulators that disagree**

`friction_rules.py`: a box, a floor, two friction numbers, and the five rules that five engines make of them.

`floating_box.py`: a box slides over a floor, and floats a little, because the engine makes the contact easier to solve.

`thrown_cube.py`: the same throw twice, the second time with a little more friction.

**In the loop, and in the robot's own computers**

`delay_budget.py`: the delay that a balancing robot survives, spent from model to hardware in the loop.

`late_alarm.py`: how late your computer wakes a program that asked for an alarm every 5 ms.

`tiny_middleware.py`: a middleware in forty lines, and a simulator that takes the camera's place without a word to the others.

`twin_predicts.py`: a digital twin of one joint follows its friction, and says when the motor will be too hot.

The robots, the arm of the video among them, are in [`software/common/rfgu/robots`](../../common/rfgu/robots/README.md).
Everything runs with MuJoCo: `pip install -e "software[sim]"`. Only `one_file_two_answers.py --engine pybullet` needs
PyBullet as well (`pip install pybullet`): pip has it ready-made for Linux only, and compiles it on Windows and on a Mac.

## Run them

| Command | What you get |
|---|---|
| `python ball_in_cup.py` | the episode's numbers |
| `python ball_in_cup.py --plot` | the same, with its figure |
| `python ball_in_cup.py --sliders` | move the settings and watch the result change |
| `python ball_in_cup.py --tries` | the things to try below |
| `python ball_in_cup.py --help` | every setting, with its unit and default |
| `python broad_phase.py` | the episode's numbers |
| `python broad_phase.py --plot` | the same, with its figure |
| `python broad_phase.py --sliders` | move the settings and watch the result change |
| `python broad_phase.py --tries` | the things to try below |
| `python broad_phase.py --help` | every setting, with its unit and default |
| `python closest_points.py` | the episode's numbers |
| `python closest_points.py --plot` | the same, with its figure |
| `python closest_points.py --sliders` | move the settings and watch the result change |
| `python closest_points.py --tries` | the things to try below |
| `python closest_points.py --help` | every setting, with its unit and default |
| `python cup_units.py` | the episode's numbers |
| `python cup_units.py --plot` | the same, with its figure |
| `python cup_units.py --sliders` | move the settings and watch the result change |
| `python cup_units.py --tries` | the things to try below |
| `python cup_units.py --help` | every setting, with its unit and default |
| `python cut_in_map.py` | the episode's numbers |
| `python cut_in_map.py --plot` | the same, with its figure |
| `python cut_in_map.py --sliders` | move the settings and watch the result change |
| `python cut_in_map.py --tries` | the things to try below |
| `python cut_in_map.py --help` | every setting, with its unit and default |
| `python delay_budget.py` | the episode's numbers |
| `python delay_budget.py --plot` | the same, with its figure |
| `python delay_budget.py --sliders` | move the settings and watch the result change |
| `python delay_budget.py --tries` | the things to try below |
| `python delay_budget.py --help` | every setting, with its unit and default |
| `python drone_two_meters.py` | the episode's numbers |
| `python drone_two_meters.py --plot` | the same, with its figure |
| `python drone_two_meters.py --sliders` | move the settings and watch the result change |
| `python drone_two_meters.py --tries` | the things to try below |
| `python drone_two_meters.py --help` | every setting, with its unit and default |
| `python factory_layout.py` | the episode's numbers |
| `python factory_layout.py --plot` | the same, with its figure |
| `python factory_layout.py --sliders` | move the settings and watch the result change |
| `python factory_layout.py --tries` | the things to try below |
| `python factory_layout.py --help` | every setting, with its unit and default |
| `python floating_box.py` | the episode's numbers |
| `python floating_box.py --plot` | the same, with its figure |
| `python floating_box.py --sliders` | move the settings and watch the result change |
| `python floating_box.py --tries` | the things to try below |
| `python floating_box.py --help` | every setting, with its unit and default |
| `python four_files.py` | the episode's numbers |
| `python four_files.py --plot` | the same, with its figure |
| `python four_files.py --sliders` | move the settings and watch the result change |
| `python four_files.py --tries` | the things to try below |
| `python four_files.py --help` | every setting, with its unit and default |
| `python friction_rules.py` | the episode's numbers |
| `python friction_rules.py --plot` | the same, with its figure |
| `python friction_rules.py --sliders` | move the settings and watch the result change |
| `python friction_rules.py --tries` | the things to try below |
| `python friction_rules.py --help` | every setting, with its unit and default |
| `python late_alarm.py` | the episode's numbers |
| `python late_alarm.py --plot` | the same, with its figure |
| `python late_alarm.py --sliders` | move the settings and watch the result change |
| `python late_alarm.py --tries` | the things to try below |
| `python late_alarm.py --help` | every setting, with its unit and default |
| `python one_file_two_answers.py` | the episode's numbers |
| `python one_file_two_answers.py --plot` | the same, with its figure |
| `python one_file_two_answers.py --sliders` | move the settings and watch the result change |
| `python one_file_two_answers.py --tries` | the things to try below |
| `python one_file_two_answers.py --help` | every setting, with its unit and default |
| `python quickhull.py` | the episode's numbers |
| `python quickhull.py --plot` | the same, with its figure |
| `python quickhull.py --sliders` | move the settings and watch the result change |
| `python quickhull.py --tries` | the things to try below |
| `python quickhull.py --help` | every setting, with its unit and default |
| `python road_test.py` | the episode's numbers |
| `python road_test.py --plot` | the same, with its figure |
| `python road_test.py --sliders` | move the settings and watch the result change |
| `python road_test.py --tries` | the things to try below |
| `python road_test.py --help` | every setting, with its unit and default |
| `python soft_finger.py` | the episode's numbers |
| `python soft_finger.py --plot` | the same, with its figure |
| `python soft_finger.py --sliders` | move the settings and watch the result change |
| `python soft_finger.py --tries` | the things to try below |
| `python soft_finger.py --help` | every setting, with its unit and default |
| `python thrown_cube.py` | the episode's numbers |
| `python thrown_cube.py --plot` | the same, with its figure |
| `python thrown_cube.py --sliders` | move the settings and watch the result change |
| `python thrown_cube.py --tries` | the things to try below |
| `python thrown_cube.py --help` | every setting, with its unit and default |
| `python tiny_middleware.py` | the episode's numbers |
| `python tiny_middleware.py --plot` | the same, with its figure |
| `python tiny_middleware.py --sliders` | move the settings and watch the result change |
| `python tiny_middleware.py --tries` | the things to try below |
| `python tiny_middleware.py --help` | every setting, with its unit and default |
| `python twin_predicts.py` | the episode's numbers |
| `python twin_predicts.py --plot` | the same, with its figure |
| `python twin_predicts.py --sliders` | move the settings and watch the result change |
| `python twin_predicts.py --tries` | the things to try below |
| `python twin_predicts.py --help` | every setting, with its unit and default |
| `python under_water.py` | the episode's numbers |
| `python under_water.py --plot` | the same, with its figure |
| `python under_water.py --sliders` | move the settings and watch the result change |
| `python under_water.py --tries` | the things to try below |
| `python under_water.py --help` | every setting, with its unit and default |
| `python wet_brakes.py` | the episode's numbers |
| `python wet_brakes.py --plot` | the same, with its figure |
| `python wet_brakes.py --sliders` | move the settings and watch the result change |
| `python wet_brakes.py --tries` | the things to try below |
| `python wet_brakes.py --help` | every setting, with its unit and default |

Needs mujoco: `pip install -e "software[all]"` (see `software/README.md`).

## Things to try

**ball_in_cup.py**: A ball falls into a cup

| Try | What to look for |
|---|---|
| `python ball_in_cup.py --r_ball 30` | a ball of 60 mm: it fits into the cup, and still the one mesh keeps it out |
| `python ball_in_cup.py --pieces 6` | six staves: a coarse cup, but an open one |
| `python ball_in_cup.py --drop 300` | from higher up: it bounces longer, and ends in the same two places |

**broad_phase.py**: Which parts may touch?

| Try | What to look for |
|---|---|
| `python broad_phase.py --tilt 0` | with the forearm parallel to an axis, the AABB is as good as the OBB |

**closest_points.py**: The closest points

| Try | What to look for |
|---|---|
| `python closest_points.py --tip_x 20` | now the right wall is the closest one, and the same walk finds it |
| `python closest_points.py --tilt 0` | a finger parallel to the wall |

**cup_units.py**: A cup in the wrong units

| Try | What to look for |
|---|---|
| `python cup_units.py --s 25.4` | drawn in millimeters, read in inches: 16,387 times the mass, 10.57 million times the inertia |
| `python cup_units.py --s 10` | drawn in millimeters, read in centimeters: 1000 times the mass, 100,000 times the inertia |
| `python cup_units.py --density 2500` | a glass cup: 277 g without its handle, and 1746 g in MuJoCo's default way |

**cut_in_map.py**: Thousands of cut-ins

| Try | What to look for |
|---|---|
| `python cut_in_map.py --T_gap 1.5` | a more careful controller brakes harder at once, and needs a little less room |
| `python cut_in_map.py --confidence 0.99` | surer: half as many kilometers again |

**delay_budget.py**: The delay that a balancing robot survives

| Try | What to look for |
|---|---|
| `python delay_budget.py --sensor 5` | a sensor without the slow filter: the same robot, with the same code, stands again |
| `python delay_budget.py --sensor 24` | 74 ms in all, a little past the limit: it doesn't fall, and it never comes to rest |
| `python delay_budget.py --w_n 20` | a controller twice as fast survives half the delay, 36.5 ms, and falls almost at once |
| `python delay_budget.py --w_n 6 --t_end 20` | a slower one survives 107.7 ms: it stands even with the slow sensor |
| `python delay_budget.py --L 0.1` | a small robot falls faster, and survives less |

**drone_two_meters.py**: A drone flies two meters to the right

| Try | What to look for |
|---|---|
| `python drone_two_meters.py --t_f 1.5` | in a hurry: it leans much more |
| `python drone_two_meters.py --t_f 4 --t_end 5` | with time: you hardly see it lean |

**factory_layout.py**: Where should the robot stand?

| Try | What to look for |
|---|---|
| `python factory_layout.py --first_y 0.1` | further away from both: the shoulder, the joint that sets the time, turns less |

**floating_box.py**: The floating box

| Try | What to look for |
|---|---|
| `python floating_box.py --speed 0.5` | a slower box floats less |
| `python floating_box.py --dt 0.0005` | a quarter of the step: it floats about half as high |
| `python floating_box.py --cone pyramidal` | MuJoCo's default, a cone with four sides: it floats about as much |

**four_files.py**: One elbow, four languages

| Try | What to look for |
|---|---|
| `python four_files.py --slip units` | radians where the file means degrees: the joint may turn by 2.8 degrees, and nothing complains |
| `python four_files.py --slip typo` | one missing letter: the MJCF file is refused, and the URDF loses its damping without a word |

**friction_rules.py**: One friction number, five answers

| Try | What to look for |
|---|---|
| `python friction_rules.py --a 0.5 --b 0.5` | two equal numbers: four rules agree, and only the product goes its own way |
| `python friction_rules.py --a 1 --b 1` | both equal to one: all five agree, a good way to compare two engines |
| `python friction_rules.py --b 0.05` | ice: from 64 mm to more than 1.2 m |

**late_alarm.py**: How late is the alarm?

| Try | What to look for |
|---|---|
| `python late_alarm.py --rate 1000` | a loop for joint control: now an alarm that comes 1 ms late is a whole period late |
| `python late_alarm.py --seconds 6` | twice as long: the median stays about the same, and the worst one tends to get worse, above all while the computer is busy |

**one_file_two_answers.py**: One file, two answers

| Try | What to look for |
|---|---|
| `python one_file_two_answers.py --m 5` | five times the mass: no difference, so a wrong mass would not have shown |
| `python one_file_two_answers.py --L 2` | four times the length: twice both periods, and the ratio stays |
| `python one_file_two_answers.py --theta0 0.05` | a small swing: 1.1584 s and 1.0032 s, the ratio stays |

**quickhull.py**: From a mesh to its convex hull

| Try | What to look for |
|---|---|
| `python quickhull.py --rings 12` | a cup with twelve corners around: fewer points, fewer steps, the same lid |

**road_test.py**: A car cuts in

| Try | What to look for |
|---|---|
| `python road_test.py --close 18` | a later cut: less room, and the test fails |
| `python road_test.py --v_ours 24` | faster by 4 m/s: the same controller fails |
| `python road_test.py --no-brakes` | a controller that doesn't look ahead: a crash |

**soft_finger.py**: A soft finger

| Try | What to look for |
|---|---|
| `python soft_finger.py --e 0.1` | a third of the stretch: a third of the angle |

**thrown_cube.py**: The same throw, twice

| Try | What to look for |
|---|---|
| `python thrown_cube.py --error 0` | the same number twice: every pair ends in the same place, to the last digit |
| `python thrown_cube.py --error 1` | one percent off: every pair ends less than 1 cm apart |
| `python thrown_cube.py --error 50` | half as much again: typically 2 cm apart, and the worst pair more than a whole cube |

**tiny_middleware.py**: A tiny middleware

| Try | What to look for |
|---|---|
| `python tiny_middleware.py --rate 200` | more pictures a second: the messages are small, and they still arrive |

**twin_predicts.py**: A twin that predicts

| Try | What to look for |
|---|---|
| `python twin_predicts.py --week 5` | asked seven weeks earlier, it already sees the date coming, but not as well |
| `python twin_predicts.py --last 2 --seed 12` | a line through only two weeks follows the noise: 3.6 weeks off, against 0.7 with the usual six (--seed 12 alone) |
| `python twin_predicts.py --noise 0.05` | five times the noise: the date moves by about a week, and with another --seed perhaps the other way |

**under_water.py**: A push under water

| Try | What to look for |
|---|---|
| `python under_water.py --F 20` | four times the push: in the end, twice the speed |

**wet_brakes.py**: Brakes on a wet road

| Try | What to look for |
|---|---|
| `python wet_brakes.py --v0 130` | faster: twice the way, with and without |
