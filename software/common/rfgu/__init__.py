"""rfgu: the shared code of Robotics from the Ground Up.

experiment  the command-line settings, figures and sliders every episode uses
realtime    a loop that keeps in step with the clock
plotting    the series' plot style
robots      the robots of the series as URDF and MJCF files, with their meshes and textures (Ep 0.5)
lie         rotations and rigid-body motions (Season 1)
kinematics  forward kinematics, Jacobians and inverse kinematics of arms (Season 2)
dynamics    rigid bodies and robot arms in motion (Season 3)

Later seasons add what earlier episodes taught, so an episode can reuse it by name, with a
comment pointing to the episode that explains it.
"""

__version__ = "0.1.0"
