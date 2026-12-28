"""Episode 0.5, the code from the video: the first simulation of the course, a pendulum in MuJoCo."""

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
    if k % 250 == 249:  # (not on screen)
        print(f"{data.time:.1f} s   {57.3 * data.qpos[0]:6.1f} deg")  # (not on screen)

# Change a number and run it again:
#   change damping="0.02" to damping="0"    no friction: the pendulum swings for ever
#   change the two -0.5 to -2               four times as long: it swings at half the speed
