"""Keeping a loop in step with the clock, as a robot's control loop must.

A robot reads its sensors and sends its commands once per tick, at the sampling rate 1/dt. The
videos show the simple form: the loop ends with sleep(dt). Each pass then lasts dt plus its own
run time, so the loop falls slowly behind the clock. A real-time controller waits for the next
tick of a monotonic clock instead, so its own run time never stretches the tick:

    clock = Clock(dt, mode="clock")     # mode "sleep": the simple form; None: as fast as possible
    for k in range(n):
        ...                             # sense, think, act
        clock.wait()                    # wait for tick k + 1

Clock.late reports how far behind the clock the loop is, in seconds.

On Windows with Python 3.10, sleep() itself is coarse: it wakes up only every 16 ms or so. The loop still
keeps pace with the clock, but single ticks come unevenly. From Python 3.11 on they are even there too.
"""

from __future__ import annotations

import time                    # perf_counter never jumps, and on Windows it is finer than monotonic


class Clock:
    def __init__(self, dt: float, mode: str | None = "clock"):
        if mode not in (None, "clock", "sleep"):
            raise ValueError("mode is None, 'clock' or 'sleep'")
        self.dt = dt
        self.mode = mode
        self.start = time.perf_counter()
        self.k = 0

    def wait(self) -> None:
        """End of a pass: wait for the next tick (clock), or for dt (sleep), or not at all (None)."""
        self.k += 1
        if self.mode == "clock":
            time.sleep(max(0.0, self.start + self.k * self.dt - time.perf_counter()))
        elif self.mode == "sleep":
            time.sleep(self.dt)

    @property
    def late(self) -> float:
        """Seconds behind the clock's last tick (negative: early)."""
        return time.perf_counter() - (self.start + self.k * self.dt)
