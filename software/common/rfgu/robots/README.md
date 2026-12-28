# The robots of the series

The six robots of the cast and the vacuum robot of Episode 0.2, each described twice: as a **URDF**, the format that most
robot software reads, and as an **MJCF** file, the format of the MuJoCo simulator. Both files describe the same links, joints,
shapes and masses. The meshes come from the 3D models that you see in the videos. Episode 0.5, "Your Robotics Toolkit", takes
the arm apart and shows what the files hold.

| Robot | Folder | What moves | Motors, in the MJCF | Sensors, in the MJCF |
|---|---|---|---|---|
| Pendulum | `pendulum` | one hinge, with a rod of 0.5 m and a ball of 1 kg | a torque at the hinge | angle, speed |
| 2-link arm | `arm2r` | two hinges | a torque at each hinge | angles, speeds |
| 6-axis arm | `arm6` | six hinges, and a gripper with two fingers that slide | a position controller at each hinge, and a force that closes the fingers | the six angles, force and torque at the wrist |
| Cart-pole | `cartpole` | a cart on a rail, and a pole that turns freely on it | a force on the cart | position, angle and their speeds |
| Rover | `rover` | two wheels: the robot drives on them and on a ball | a speed controller at each wheel | wheel angles, gyroscope, accelerometer |
| Quadrotor | `quadrotor` | four propellers: the robot flies | the thrust of each propeller, and the torque that comes with it | gyroscope, accelerometer, position |
| Vacuum robot | `vacuum` | two wheels, two brushes, and a bumper that gives way | a speed controller at each wheel and brush | wheel angles, bumper, gyroscope, four cliff sensors |

## What a folder holds

| File | What it is |
|---|---|
| `<robot>.urdf` | the robot as a URDF |
| `<robot>.xml` | the robot as an MJCF file, with its motors and sensors |
| `scene.xml` | the same robot on a floor, with light: open this one to simulate it |
| `meshes/` | what you see: a mesh for each link and material, in meters |
| `textures/` | the colors of the meshes |

Both formats describe a link three times:

| | In the URDF | In the MJCF |
|---|---|---|
| what you see: meshes with their textures | `<visual>` | `<geom class="visual">` |
| what can touch: a few simple shapes | `<collision>` | `<geom class="collision">` |
| how hard it is to move: mass, center of mass, inertia | `<inertial>` | `<inertial>` |

Lengths are in meters, angles in radians, masses in kilograms.

## Use them

MuJoCo has to be installed: `pip install -e "software[sim]"`, from the repository's folder.

Look at a robot in MuJoCo's own window, and move its motors with the sliders on the right:

```bash
python -m mujoco.viewer --mjcf=software/common/rfgu/robots/arm6/scene.xml
```

Or simulate it in a program:

```python
import mujoco
from rfgu import robots

model = robots.load("arm6")                    # the arm on a floor
data = mujoco.MjData(model)
data.ctrl[:6] = [0.5, -0.4, 0.9, 0, -0.5, 0]   # where the six joints have to go [rad]
for k in range(1500):                          # 3 s, in steps of 2 ms
    mujoco.mj_step(model, data)
print(data.site("tcp").xpos.round(2))          # where the tip of the gripper is [m]
```

It prints `[0.19 0.11 0.22]`. `robots.load("arm6", "arm6.urdf")` loads the URDF, and `robots.path("arm6", "arm6.urdf")` says where the file is, for other
programs.

## Good to know

- **Motors, most sensors, the floor and the light are only in the MJCF files.** A URDF has no place for them.
- **A URDF doesn't say whether the robot can leave its place.** The program that loads it decides. MuJoCo holds the base of the
  rover, the quadrotor and the vacuum robot still when it loads their URDF, and lets them go when it loads their MJCF file.
- **In ROS, a mesh needs the name of its package.** In the URDF, `meshes/forearm_white.obj` becomes
  `package://my_robots/meshes/forearm_white.obj`, with the name of your own package.
- **These are models for learning, not data sheets.** The sizes are those of our 3D models. The pendulum's mass and length are
  those of Episode 0.5, and the arm's masses and torques are close to those of a UR5. The other masses are typical values. The
  mass of a link is shared out over its parts, and its center of mass and its inertia follow from their shapes.
- **You may use them in your own projects.** The models are under the [MIT license](../../../LICENSE), with their meshes and
  their textures.
- **Both files say the same.** We compared them at 1,000 random poses of each robot: the places of the links, the mass matrix and
  the forces of gravity agree.
