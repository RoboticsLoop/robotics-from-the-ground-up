"""Episode 0.1, the code from the video: a cart drives to its goal by sensing, thinking and acting."""

from time import sleep

x_d, x = 2.0, 0.0             # goal, start [m]
K_p, eta, dt = 1.0, 0.8, 0.1  # [1/s], slip, [s]

for k in range(80):
    y = x                     # SENSE
    u = K_p * (x_d - y)       # THINK
    x = x + eta * u * dt      # ACT
    sleep(dt)                 # wait one tick
    print(f"{(k + 1) * dt:4.1f} s   x = {x:.3f} m")  # (not on screen)

# Change a number and run it again:
#   dt = 1.5     the cart jumps past the goal, comes back, and settles (Ctrl+C stops the program)
#   dt = 2.6     every correction overshoots more than the last, and the cart runs away
#   eta = 0.5    the wheels slip more: the cart is slower, but it still heads for the goal
#   K_p = 3.0    a higher gain: the cart arrives about three times sooner
