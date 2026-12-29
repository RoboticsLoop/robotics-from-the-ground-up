# Robotics from the Ground Up

The code from the episodes of **Robotics from the Ground Up**, a course on YouTube that teaches the theory of
robotics, from first principles to advanced topics.

- **Videos:** [Robotics Loop](https://www.youtube.com/@RoboticsLoop)
- **En Español:** [Robotics Loop en Español](https://www.youtube.com/@RoboticsLoopES)

Every episode has a folder here, with two things in it:

- **The code from the video**, exactly as it stands on the screen: `video_code.py`. It is short, and it runs alone.
- **Experiments** on the same subject, with figures, sliders and settings to change, and a list of things to try.

You need no robot. Everything runs on your computer, in Python.

## Episodes

| Episode | Watch | Code |
|---|---|---|
| **0.1** What Makes a Machine a Robot? | [English](https://youtu.be/1X1ZNh-B574) · [Español](https://youtu.be/WiwtmgHxYDI) | [the code](software/s00-orientation/e01-what-makes-a-machine-a-robot/) |
| **0.2** Anatomy of a Robot: Meet the Cast | [English](https://youtu.be/QZ-t4pnoNO0) · [Español](https://youtu.be/jhESGlP3LgE) | [the code](software/s00-orientation/e02-anatomy-of-a-robot-meet-the-cast/) |
| **0.3** Models, Approximations and Error | [English](https://youtu.be/NZDtiRw9860) · [Español](https://youtu.be/xAj4pPFZxdg) | [the code](software/s00-orientation/e03-models-approximations-and-error/) |
| **0.4** The Mathematics of Robotics | [English](https://youtu.be/ENmY1C1b1TU) · [Español](https://youtu.be/tiHI9Op-D-Y) | [the code](software/s00-orientation/e04-the-mathematics-of-robotics/) |
| **0.5** Your Robotics Toolkit | [English](https://youtu.be/homPUu0hXgQ) · [Español](https://youtu.be/MHYF0jn7n-Y) | [the code](software/s00-orientation/e05-your-robotics-toolkit/) |
| **0.6** The Map of Physics for Robotics | [English](https://youtu.be/R1lK9b5IraA) · [Español](https://youtu.be/LR9Pq7JWr1s) | [the code](software/s00-orientation/e06-the-map-of-physics-for-robotics/) |
| **0.7** Robot Simulators: From CAD Files to Digital Twins | [English](https://youtu.be/GFMoZeCfcOU) · [Español](https://youtu.be/elF6ouag898) | [the code](software/s00-orientation/e07-robot-simulators-from-cad-files-to-digital-twins/) |
| **0.8** Git and GitHub: The Full Tutorial | [English](https://youtu.be/hvc1uBLRa0s) · [Español](https://youtu.be/tZFEeG3SQao) | [the code](software/s00-orientation/e08-git-and-github-the-full-tutorial/) |
| **0.9** If AI Can Drive the Robot, Why Learn the Fundamentals? | [English](https://youtu.be/Twj-ePdmyeE) · [Español](https://youtu.be/qGX9DKEMCLo) | [the code](software/s00-orientation/e09-if-ai-can-drive-the-robot-why-learn-the-fundamentals/) |

An episode's code arrives here when its video comes out.

## Posters

Two maps of what robotics is built on, to print and to mark, with a small drawing and the formula of every topic.
[`posters/`](posters/) shows them.

| Poster | English | Español |
|---|---|---|
| **The Map of Mathematics for Robotics**: 11 fields, 73 topics | [PDF](https://github.com/RoboticsLoop/robotics-from-the-ground-up/raw/main/posters/The_Map_of_Mathematics_for_Robotics.pdf) | [PDF](https://github.com/RoboticsLoop/robotics-from-the-ground-up/raw/main/posters/El_Mapa_de_las_Matematicas_para_la_Robotica.pdf) |
| **The Map of Physics for Robotics**: 12 fields, 76 topics | [PDF](https://github.com/RoboticsLoop/robotics-from-the-ground-up/raw/main/posters/The_Map_of_Physics_for_Robotics.pdf) | [PDF](https://github.com/RoboticsLoop/robotics-from-the-ground-up/raw/main/posters/El_Mapa_de_la_Fisica_para_la_Robotica.pdf) |

## Set up

You do this once, for all the episodes. You need [Python](https://www.python.org/downloads/) 3.10 or newer and
[git](https://git-scm.com/downloads). On Ubuntu or Debian, two parts of Python come separately:
`sudo apt install python3-venv python3-tk`.

On a Mac or on Linux, paste this into a terminal:

```bash
git clone https://github.com/RoboticsLoop/robotics-from-the-ground-up.git
cd robotics-from-the-ground-up
python3 -m venv .venv
source .venv/bin/activate
pip install -e software
```

On Windows, paste this into the Command Prompt (PowerShell may refuse the fourth line):

```bat
git clone https://github.com/RoboticsLoop/robotics-from-the-ground-up.git
cd robotics-from-the-ground-up
py -m venv .venv
.venv\Scripts\activate
pip install -e software
```

Now the course has a Python of its own, in the folder `.venv`, with NumPy, SciPy, SymPy, Matplotlib and the course's
own code. In a new terminal, only the second and the fourth line are needed again.

These lines use `venv`, because it comes with Python. Another tool that makes environments works just as well, such as
conda or uv: use the one that suits you best, or the one you already use. Make an environment with Python 3.10 or newer,
activate it, and install the code with the last line. With uv, that line begins with `uv pip`.

Then run the code from the first video:

```bash
cd software/s00-orientation/e01-what-makes-a-machine-a-robot
python video_code.py
```

[`software/README.md`](software/README.md) shows how to run the experiments, with their figures and sliders.

## License

Everything here is open: use it, change it and share it, also commercially, as long as you give
credit to Jorge Vilchis, [Robotics Loop](https://www.youtube.com/@RoboticsLoop).

| What | License |
|---|---|
| Code | [MIT](LICENSES/MIT.txt) |
| Text and pictures | [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt): what is made from them stays open |

[`LICENSE.md`](LICENSE.md) has the details and a ready line for the credit. The name Robotics
Loop™ and its logo are not part of these licenses.
