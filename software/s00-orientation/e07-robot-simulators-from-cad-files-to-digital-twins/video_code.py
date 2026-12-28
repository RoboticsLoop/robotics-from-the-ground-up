"""Episode 0.7, the code from the video: Algorithm simulate: the robot's own loop around a simulated world."""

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

# --- not on screen: print the log ---
for t, y, u, x in log[:3] + log[9::15]:
    print(f"{t:5.2f} s   y = {y:7.4f} rad   u = {u:6.3f} N m   x = {x:7.4f} rad")
print("real time" if hardware else "as fast as it can",
      "| seconds on the wall clock:", round(perf_counter() - start, 1))

# Change a number and run it again:
#   hardware = True     the same numbers, now in 2 s on the wall clock
#   K_d = 0.0     the controller no longer slows it down: it swings past the goal, wider each time
#   dt = 0.1     the controller looks only 10 times a second: the rod swings ever wilder
