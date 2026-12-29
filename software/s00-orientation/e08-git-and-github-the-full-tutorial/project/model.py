"""The arm as a model for MuJoCo, made from the numbers in arm.yaml."""

arm = {}
for line in open("arm.yaml"):
    name, value = line.split("#")[0].split(":")
    arm[name] = float(value)

XML = """
<mujoco model="two-link-arm">
  <option gravity="0 0 0" integrator="implicitfast"/>
  <default>
    <joint axis="0 0 1" armature="0.05"/>
    <geom type="capsule" size="0.02"/>
    <position kp="{kp}" kv="{kd}" forcerange="-10 10"/>
  </default>
  <worldbody>
    <body name="link_1">
      <joint name="q1"/>
      <geom fromto="0 0 0 {link_1} 0 0"/>
      <body name="link_2" pos="{link_1} 0 0">
        <joint name="q2"/>
        <geom fromto="0 0 0 {link_2} 0 0"/>
        <site name="tool" pos="{link_2} 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="q1"/>
    <position joint="q2"/>
  </actuator>
</mujoco>
""".format(**arm)
