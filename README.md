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

An episode's code arrives here when its video comes out.

## Set up

You need Python 3.10 or newer, and git. In a terminal:

```bash
git clone https://github.com/RoboticsLoop/robotics-from-the-ground-up.git
cd robotics-from-the-ground-up
python3 -m venv .venv                  # a Python of its own for the course; on Windows: py -m venv .venv
source .venv/bin/activate              # on Windows: .venv\Scripts\activate
pip install -e software                # NumPy, SciPy, SymPy, Matplotlib and the course's own code
```

On Windows, type these lines in the Command Prompt: PowerShell may refuse the second one. On Ubuntu or Debian, first
install the parts of Python that come separately: `sudo apt install python3-venv python3-tk`.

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
