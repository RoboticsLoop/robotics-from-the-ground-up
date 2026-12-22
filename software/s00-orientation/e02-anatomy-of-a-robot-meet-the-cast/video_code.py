"""Episode 0.2, the code from the video: a vacuum robot's loop, 20 times per second, with no map."""

# --- not on screen: the robot and the room, from robot_anatomy.py ---
from robot_anatomy import DOCK, VacuumRobot, World

world, robot = World(), VacuumRobot(*DOCK)
n_ticks = 12000                            # 10 minutes

# --- on screen ---
import time

DT = 0.05                                  # s: 20 ticks per second

for k in range(n_ticks):
    bump, drop = robot.sense(world)        # SENSE
    v, w, event = robot.think(bump, drop)  # THINK
    robot.act(world, v, w, DT)             # ACT
    time.sleep(DT)                         # wait one tick
    if event:  # (not on screen)
        print(f"{k * DT:6.2f} s  {event} at x = {robot.x:.2f} m, y = {robot.y:.2f} m")  # (not on screen)

# Change a number and run it again:
#   n_ticks = 1200    one minute is enough to see it meet a wall, the sofa and the stairs
