"""One way to run every episode's code: the episode's numbers, its figure, and live sliders.

An episode script describes its experiment once:

    from rfgu.experiment import Experiment, Param

    def run(k_p, dt, t_end):            # the episode's code: returns what report() and plot() need
        ...

    def report(r, p):                   # print the numbers the video shows (p holds the settings)
        ...

    def plot(fig, r, p):                # draw on fig (a matplotlib Figure or SubFigure)
        ax = fig.add_subplot()
        ...

    EXPERIMENT = Experiment(
        "Sense-think-act loop", run, report, plot,
        params=[Param("k_p", 1.0, 0.0, 30.0, "1/s", "feedback gain"),
                Param("dt", 0.1, 0.01, 3.0, "s", "loop period"),
                Param("method", "euler", choices=["euler", "rk4"], help="integrator")],
        tries=[("--dt 1.5", "the cart overshoots the target, then settles"),
               ("--dt 2.6", "the loop is unstable: every correction is too big")])

    if __name__ == "__main__":
        EXPERIMENT.main()

and gets, with no more code:

    python script.py                 the episode's numbers
    python script.py --k_p 3         the same run with another setting (every Param is a flag)
    python script.py --plot          the figure, in a window
    python script.py --save f.png    the figure, in a file
    python script.py --sliders       a window with a slider per setting: move one and the run repeats
    python script.py --tries         the things to try, with what to look for
    python script.py --check         run the default and every try with no window (the tests use it)
    python script.py --live          an interactive window of the episode's own, when it has one
                                     (push the arm with the mouse, drive the robot with the keys, ...)

In Jupyter, `import script` and then `script.EXPERIMENT.show("--dt 1.5")` runs one case inline, and
`script.EXPERIMENT.interact()` gives the sliders (with ipywidgets installed).

Flags use the names of the math (--k_p, --x_d, --dt), as the code does. An optional verify(r, p)
checks the default run's numbers (the ones the video shows) and runs with --check. For settings that
can't work together, run() raises SystemExit("why"): the reason is shown, in the slider window too.
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import shlex
import sys
import tempfile
import time
from dataclasses import dataclass, field
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Callable, Sequence

# Optional packages and the extra of software/pyproject.toml that installs each one.
EXTRA_FOR = {"mujoco": "sim", "cv2": "vision", "open3d": "clouds", "torch": "learning", "torchvision": "learning",
             "osqp": "control", "casadi": "control", "pycolmap": "colmap", "small_gicp": "clouds", "gtsam": "graphs",
             "ompl": "planning"}


@dataclass
class Param:
    """A setting of the experiment: a command-line flag and, if it has a range, a slider."""

    name: str
    default: Any
    lo: float | None = None          # slider range; None: no slider
    hi: float | None = None
    unit: str = ""
    help: str = ""
    choices: Sequence[Any] | None = None   # a fixed set of values: radio buttons
    step: float | None = None        # slider step; integers default to 1

    @property
    def kind(self) -> type:
        if isinstance(self.default, bool):
            return bool
        if isinstance(self.default, int):
            return int
        if isinstance(self.default, float):
            return float
        return str

    @property
    def grid(self) -> float:
        """The step of the slider. A slider with a step stops only at lo, lo + step, lo + 2 step, ..., and the default
        has to be one of these stops, or the slider starts beside it. So: this setting's own step if that holds,
        else the largest 1, 2 or 5 times a power of ten that allows it, with 100 stops or more."""
        whole = self.kind is int
        top = self.step or (1 if whole else (self.hi - self.lo) / 100)
        powers = range(math.ceil(math.log10(top)), -1 if whole else -10, -1)
        rounds = [r for e in powers for m in (5, 2, 1) if (r := float(f"{m}e{e}")) <= top * (1 + 1e-9)]
        for step in ([self.step] if self.step else []) + rounds:
            stops = (self.default - self.lo) / step
            if abs(stops - round(stops)) < 1e-6:
                return int(step) if whole else step
        return top

    def clean(self, value: float) -> float:
        """What a slider means by 0.7999999999999999: 0.8."""
        return int(round(value)) if self.kind is int else float(f"{value:.12g}")


@dataclass
class Experiment:
    title: str
    run: Callable[..., Any]
    report: Callable[[Any, SimpleNamespace], None] | None = None
    plot: Callable[[Any, Any, SimpleNamespace], None] | None = None
    params: list[Param] = field(default_factory=list)
    tries: list[tuple[str, str]] = field(default_factory=list)
    realtime: bool = False           # adds --realtime [clock|sleep] for code that stands for a robot's loop
    needs: Sequence[str] = ()        # optional packages, such as "mujoco" or "torch"
    verify: Callable[[Any, SimpleNamespace], None] | None = None
    figsize: tuple[float, float] = (9.0, 6.0)
    live: Callable[[SimpleNamespace], None] | None = None    # an interactive window of the episode's own
    live_help: str = ""                                      # what --live does, for --help and the README

    # ------------------------------------------------------------------ settings
    def parser(self) -> argparse.ArgumentParser:
        doc = inspect.getmodule(self.run).__doc__ or self.title
        ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
        for p in self.params:
            unit = f" [{p.unit}]" if p.unit else ""
            text = f"{p.help}{unit} (default {p.default})".replace("%", "%%")   # argparse formats its help texts
            if p.kind is bool:
                ap.add_argument(f"--{p.name}", default=p.default, action=argparse.BooleanOptionalAction, help=text)
            else:
                ap.add_argument(f"--{p.name}", type=p.kind, default=p.default, choices=p.choices, help=text)
        if self.realtime:
            ap.add_argument("--realtime", nargs="?", const="clock", choices=["clock", "sleep"], default=None,
                            help="run the loop in real time, one pass per tick: wait for the clock's next tick "
                                 "(clock, the default) or end each pass with sleep(dt) (sleep)")
        out = ap.add_argument_group("output")
        out.add_argument("--plot", action="store_true", help="show the figure")
        out.add_argument("--save", metavar="FILE", help="save the figure to FILE (png, pdf or svg)")
        out.add_argument("--sliders", action="store_true", help="a window with sliders: move one and the run repeats")
        out.add_argument("--tries", action="store_true", help="list the things to try and what to look for")
        out.add_argument("--check", action="store_true", help="run the default and every try, with no window")
        if self.live:
            out.add_argument("--live", action="store_true", help=self.live_help or "an interactive window")
        return ap

    def settings(self, flags: str | Sequence[str] = "") -> SimpleNamespace:
        """The settings for these flags (a string or a list), defaults for the rest."""
        argv = shlex.split(flags) if isinstance(flags, str) else list(flags)
        return self._settings(self.parser().parse_args(argv))

    def _settings(self, args: argparse.Namespace) -> SimpleNamespace:
        values = {p.name: getattr(args, p.name) for p in self.params}
        if self.realtime:
            values["realtime"] = getattr(args, "realtime", None)
        return SimpleNamespace(**values)

    def _call(self, p: SimpleNamespace) -> Any:
        wanted = inspect.signature(self.run).parameters
        return self.run(**{k: v for k, v in vars(p).items() if k in wanted})

    def _figure(self, result: Any, p: SimpleNamespace, interactive: bool):
        import matplotlib
        if not interactive:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from rfgu.plotting import style
        style()
        fig = plt.figure(figsize=self.figsize, layout="constrained")
        fig.suptitle(self.title)
        self.plot(fig, result, p)
        return fig

    # ------------------------------------------------------------------ running
    def main(self, argv: Sequence[str] | None = None) -> None:
        args = self.parser().parse_args(argv)
        if args.tries:
            self.print_tries()
            return
        if not self.available():
            return
        if args.check:
            sys.exit(self.check())
        p = self._settings(args)
        if getattr(args, "live", False):
            self.live(p)
            return
        if args.sliders:
            self.sliders(p)
            return
        result = self._call(p)
        if self.report:
            self.report(result, p)
        if not (args.plot or args.save):
            return
        if not self.plot:
            print("this experiment has no figure")
            return
        fig = self._figure(result, p, interactive=args.plot)
        if args.save:
            fig.savefig(args.save, dpi=120)
            print(f"figure saved to {args.save}")
        if args.plot and self._window():
            import matplotlib.pyplot as plt
            plt.show()

    @staticmethod
    def _window() -> bool:
        """Can Matplotlib open a window on this computer? If not, say what helps."""
        import matplotlib
        if matplotlib.get_backend().lower() != "agg":
            return True
        print("Matplotlib can't open a window here. --save figure.png puts the figure in a file. On Linux a window "
              "needs Tk; on Ubuntu, for example: sudo apt install python3-tk")
        return False

    def available(self) -> bool:
        missing = []
        for name in self.needs:
            try:
                __import__(name)
            except ImportError:
                missing.append(name)
        if missing:
            extras = sorted({EXTRA_FOR.get(m, "all") for m in missing})
            print(f"{self.title}: needs {', '.join(missing)}. Install it with "
                  f"pip install -e \"software[{','.join(extras)}]\" (see software/README.md).")
            return False
        return True

    def print_tries(self) -> None:
        script = os.path.basename(sys.argv[0]) or "script.py"
        print(f"Things to try with {script}:\n")
        for flags, note in self.tries:
            print(f"  python {script} {flags}\n      {note}\n")

    def check(self) -> int:
        """Run the default settings and every try, report and draw each without a window. 0 if all ran."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cases = [("", "default")] + list(self.tries)
        failures = 0
        tmp = tempfile.mkdtemp(prefix="rfgu_check_")
        for i, (flags, _) in enumerate(cases):
            argv = [a for a in shlex.split(flags) if a not in ("--plot", "--sliders")]
            argv = [a for a in argv if not a.startswith("--realtime")]
            t0 = time.monotonic()
            try:
                p = self.settings(argv)
                if self.realtime:
                    p.realtime = None
                result = self._call(p)
                if self.report:
                    self.report(result, p)
                if i == 0 and self.verify:
                    self.verify(result, p)
                if self.plot:
                    fig = plt.figure(figsize=self.figsize, layout="constrained")
                    self.plot(fig, result, p)
                    fig.savefig(os.path.join(tmp, "check.png"), dpi=40)
                    plt.close(fig)
                print(f"[check] ok   {flags or '(default)'}  {time.monotonic() - t0:.2f} s")
            except SystemExit as e:
                if e.code not in (0, None):
                    failures += 1
                    print(f"[check] FAIL {flags or '(default)'}: exit {e.code}")
            except Exception as e:  # noqa: BLE001 - a check reports every failure
                failures += 1
                print(f"[check] FAIL {flags or '(default)'}: {type(e).__name__}: {e}")
        return 1 if failures else 0

    # ------------------------------------------------------------------ notebooks
    def show(self, flags: str = "") -> None:
        """Run one case and show its numbers and figure inline (Jupyter) or in a window. It returns nothing, because
        Jupyter would write it all out below the figure; run() gives the results themselves."""
        p = self.settings(flags)
        if self.realtime:
            p.realtime = None
        result = self._call(p)
        if self.report:
            self.report(result, p)
        if self.plot:
            import matplotlib.pyplot as plt
            self._figure(result, p, interactive=True)
            plt.show()

    def interact(self) -> None:
        """Sliders in Jupyter (needs ipywidgets); without it, the default case."""
        try:
            import ipywidgets as w
        except ImportError:
            print("ipywidgets is not installed: showing the default case. "
                  "pip install -e \"software[notebooks]\" adds the sliders.")
            self.show()
            return
        controls = {}
        for q in self.params:
            if q.choices:
                controls[q.name] = w.Dropdown(options=list(q.choices), value=q.default, description=q.name)
            elif q.kind is bool:
                controls[q.name] = w.Checkbox(value=q.default, description=q.name)
            elif q.lo is not None and q.hi is not None and q.kind is int:
                controls[q.name] = w.IntSlider(value=q.default, min=int(q.lo), max=int(q.hi), step=q.grid,
                                               description=q.name)
            elif q.lo is not None and q.hi is not None:
                digits = max(0, *(-Decimal(repr(float(v))).normalize().as_tuple().exponent for v in (q.lo, q.grid)))
                controls[q.name] = w.FloatSlider(value=q.default, min=q.lo, max=q.hi, step=q.grid,
                                                 readout_format=f".{min(digits, 6)}f", description=q.name)

        def update(**changed):
            p = self.settings()
            for q in self.params:
                if q.name in changed:
                    v = changed[q.name]
                    setattr(p, q.name, q.clean(v) if q.kind in (int, float) and not q.choices else v)
            if self.realtime:
                p.realtime = None
            try:
                result = self._call(p)
            except SystemExit as e:                           # settings that can't work: say why, and go on
                print(e)
                return
            if self.report:
                self.report(result, p)
            if self.plot:
                import matplotlib.pyplot as plt
                self._figure(result, p, interactive=True)
                plt.show()

        w.interact(update, **controls)

    # ------------------------------------------------------------------ sliders window
    def sliders(self, p: SimpleNamespace) -> None:
        """A window with the figure on top and the settings below it: move one and the run repeats."""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import CheckButtons, RadioButtons, Slider
        from rfgu.plotting import style
        style()
        if not self.plot:
            print("this experiment has no figure to show")
            return
        if not self._window():
            return
        movable = [q for q in self.params if q.lo is not None and q.hi is not None
                   and q.kind in (int, float) and not q.choices]
        toggles = [q for q in self.params if q.kind is bool]
        radios = [q for q in self.params if q.choices]
        row = 0.32                                            # inches per slider
        group = 0.24 * max([len(q.choices) for q in radios] + [len(toggles), 0])
        h_ctrl = row * len(movable) + (group + 0.2 if group else 0) + 0.25
        w_fig, h_fig = self.figsize
        fig = plt.figure(figsize=(w_fig, h_fig + h_ctrl), layout="constrained")
        top, bottom = fig.subfigures(2, 1, height_ratios=[h_fig, h_ctrl])
        fig.suptitle(self.title)
        if self.realtime:
            p.realtime = None
        sliders, radio_widgets = [], []
        checks = None

        def redraw(_=None):
            for q, s in zip(movable, sliders):
                setattr(p, q.name, q.clean(s.val))
            if checks is not None:
                for q, on in zip(toggles, checks.get_status()):
                    setattr(p, q.name, on)
            for q, r in zip(radios, radio_widgets):
                label = r.value_selected
                setattr(p, q.name, next(c for c in q.choices if str(c) == label))
            top.clear()
            try:
                self.plot(top, self._call(p), p)
            except (Exception, SystemExit) as e:  # noqa: BLE001 - a bad setting shows a message, not a crash
                top.clear()
                ax = top.add_subplot()
                ax.axis("off")
                text = str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
                ax.text(0.5, 0.5, text, ha="center", va="center", wrap=True)
            fig.canvas.draw_idle()

        y = 1.0 - 0.1 / h_ctrl
        for q in movable:
            y -= row / h_ctrl
            ax = bottom.add_axes((0.24, y + 0.2 * row / h_ctrl, 0.56, 0.6 * row / h_ctrl))
            step = q.grid if q.step or q.kind is int else None     # None: it stops anywhere
            unit = f" [{q.unit}]" if q.unit else ""
            s = Slider(ax, f"{q.name}{unit}", q.lo, q.hi, valinit=getattr(p, q.name), valstep=step)
            s.on_changed(redraw)
            sliders.append(s)
        groups = ([None] if toggles else []) + radios
        if groups:
            width = 0.9 / len(groups)
            for j, q in enumerate(groups):
                ax = bottom.add_axes((0.05 + j * width, 0.05, 0.92 * width, group / h_ctrl))
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if q is None:
                    checks = CheckButtons(ax, [t.name for t in toggles], [getattr(p, t.name) for t in toggles])
                    checks.on_clicked(redraw)
                else:
                    ax.set_title(q.name, fontsize=9, loc="left")
                    labels = [str(c) for c in q.choices]
                    r = RadioButtons(ax, labels, active=labels.index(str(getattr(p, q.name))))
                    r.on_clicked(redraw)
                    radio_widgets.append(r)
        redraw()
        plt.show()
