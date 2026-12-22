# Software

The code of the episodes of *Robotics from the Ground Up*. It needs no robot: everything runs on a
computer, in Python, and in simulation.

## The code from a video

Open the episode's folder. Its page begins with **the code from the video**, exactly as it
stands on the screen, and the same lines are in the file `video_code.py`. It is short, it needs
no options, and it runs alone:

```bash
cd software/s00-orientation/e01-what-makes-a-machine-a-robot
python video_code.py
```

Under the code, the page shows what it prints, and which numbers to change to see something
else happen. Then come the **experiments**: longer scripts on the same subject, with figures,
sliders and many settings.

Every season has a folder, and in it every episode has one: Episode 0.1 is in
`s00-orientation/e01-what-makes-a-machine-a-robot`. The season's page lists its episodes.

## Set up

You need Python 3.10 or newer, and git. From the repository's folder:

```bash
python3 -m venv .venv                  # a Python of its own for the course; on Windows: py -m venv .venv
source .venv/bin/activate              # on Windows: .venv\Scripts\activate
pip install -e software                # NumPy, SciPy, SymPy, Matplotlib and the course's own code
```

On Windows, type these lines in the Command Prompt: PowerShell may refuse the second one. On Ubuntu or Debian, first
install the parts of Python that come separately: `sudo apt install python3-venv python3-tk`.

Some things need more, and they say so when it is missing:

```bash
pip install -e "software[notebooks]"   # Jupyter and its sliders
```

## Running an experiment

Besides `video_code.py`, an episode's folder holds its experiments: they print more numbers,
draw figures, and let you change every setting and watch what happens. All of them take the same
options:

```bash
cd software/s00-orientation/e01-what-makes-a-machine-a-robot
python explore.py              # the numbers
python explore.py --dt 1.5     # the same with another setting: every setting is a flag
python explore.py --plot       # the figure, in a window
python explore.py --sliders    # a slider per setting: move one and the run repeats
python explore.py --tries      # things to try, and what to look for
python explore.py --help       # every setting, with its unit and default
python explore.py --save f.png # the figure, in a file
```

The settings use the names of the math: `--k_p` is `K_p`, `--x_d` is `x_d`, `--dt` is `dt`.
Each episode's page lists its things to try. They are experiments to run, not exercises:
each one says what to look for.

In Jupyter, open a notebook in the episode's folder and import the script:

```python
import explore as ep
ep.EXPERIMENT.show("--dt 1.5")   # one case, with its numbers and figure
ep.EXPERIMENT.interact()         # sliders (with ipywidgets installed)
```

## What is where

```
software/
├── pyproject.toml                  the package rfgu and the packages it needs
├── common/rfgu/                    the course's shared code (see common/README.md)
└── s00-orientation/                a season
    └── e01-what-makes-a-machine-a-robot/
        ├── README.md               the code from the video, the experiments, things to try
        ├── video_code.py           the code from the video, as it stands on the screen
        └── explore.py              an experiment
```

## How the code is written

- **The code from the video is easy to find.** It is always `video_code.py` (a second listing:
  `video_code_<name>.py`), and it is what the screen shows, line by line. What the video leaves
  out, such as a print, is marked `(not on screen)`. Where the video draws a part of a second
  listing as a picture, the episode's page says so.
- **The math's names.** Variables are named like the math, in every language of the course:
  `x_d`, `k_p`, `eta`, `dt`.
- **Real time.** Code that stands for a robot's control loop keeps real time behind
  `--realtime`: each pass waits for the next tick of the clock (`rfgu.realtime.Clock`), so the
  loop runs at its sampling rate. The videos show the simple form, `sleep(dt)`.
- **An episode's folder runs on its own**, with the packages above and the shared code in `rfgu`.

## License

The code is under the [MIT license](LICENSE), the text and pictures under
[CC BY-SA 4.0](../LICENSES/CC-BY-SA-4.0.txt). Copyright 2026 Jorge Vilchis (Robotics Loop); how to
give credit: [`../LICENSE.md`](../LICENSE.md).
