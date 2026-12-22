# 0.1 What Makes a Machine a Robot?

*A dishwasher, a drone and a Mars rover: which of them are robots, and why?*

Your first time here? [Set up the code](../../../README.md#set-up) once, for all the episodes. The commands
on this page run in this episode's folder, `software/s00-orientation/e01-what-makes-a-machine-a-robot`.

## The code from the video

[`video_code.py`](video_code.py): a cart drives to its goal by sensing, thinking and acting.

```python
from time import sleep

x_d, x = 2.0, 0.0             # goal, start [m]
K_p, eta, dt = 1.0, 0.8, 0.1  # [1/s], slip, [s]

for k in range(80):
    y = x                     # SENSE
    u = K_p * (x_d - y)       # THINK
    x = x + eta * u * dt      # ACT
    sleep(dt)                 # wait one tick
```

`python video_code.py` runs it and prints:

```
 0.1 s   x = 0.160 m
 0.2 s   x = 0.307 m
 0.3 s   x = 0.443 m
 0.4 s   x = 0.567 m
...
 7.9 s   x = 1.997 m
 8.0 s   x = 1.997 m
```

Change it in the file and run it again:

| Change | What happens |
|---|---|
| `dt = 1.5` | the cart jumps past the goal, comes back, and settles (Ctrl+C stops the program) |
| `dt = 2.6` | every correction overshoots more than the last, and the cart runs away |
| `eta = 0.5` | the wheels slip more: the cart is slower, but it still heads for the goal |
| `K_p = 3.0` | a higher gain: the cart arrives about three times sooner |

The loop keeps real time: it takes 8 s, one pass every 0.1 s, as the video explains. Stop it with
Ctrl+C.

## Experiments

`explore.py` runs the same three lines with every setting as a flag and a slider, and plots what
happens. It also compares the loop with an open-loop plan that never looks at the sensor, and can
add noise to the sensor.

In series notation:

```
sense:  y_k = x_k + n_k                    (n_k: sensor noise, zero by default)
think:  u_k = K_p (x_d - y_k)              (feedback)    or  u_k = u_plan (open loop)
act:    x_{k+1} = x_k + eta u_k dt         (eta: fraction of the commanded speed delivered)
```

With a perfect sensor, the error `e_k = x_d - x_k` obeys `e_{k+1} = r e_k` with
`r = 1 - eta K_p dt`. The loop converges if and only if `0 < eta K_p dt < 2`.

## Run them

| Command | What you get |
|---|---|
| `python explore.py` | the episode's numbers |
| `python explore.py --plot` | the same, with its figure |
| `python explore.py --sliders` | move the settings and watch the result change |
| `python explore.py --realtime` | the loop in real time, one pass per tick |
| `python explore.py --tries` | the things to try below |
| `python explore.py --help` | every setting, with its unit and default |

## Things to try

| Try | What to look for |
|---|---|
| `python explore.py --dt 1.5` | r = -0.2: each correction goes too far, so the cart overshoots the target, then settles |
| `python explore.py --dt 2.6` | r = -1.08: every correction is bigger than the error it fixes, and the cart runs away |
| `python explore.py --k_p 20` | a high gain overshoots too: what counts is the product eta K_p dt, not K_p alone |
| `python explore.py --eta 0.5` | weaker wheels: the open-loop plan stops at 1 m, while feedback still reaches 2 m, only more slowly |
| `python explore.py --noise 0.05` | a noisy sensor: the commands jump with every reading, and the cart jitters near x_d |

## Real time

On a robot, the loop must keep in step with the world: one pass per tick, at the sampling rate
`1/dt`. The video's loop ends with `sleep(dt)`, the simple form: each pass lasts `dt` plus the
loop's own run time, so the loop falls slowly behind the clock. `python explore.py --realtime`
paces the loop the way a real-time controller does: each pass waits for the next tick of a clock.
`--realtime sleep` uses `sleep(dt)`; compare how late the two finish.
