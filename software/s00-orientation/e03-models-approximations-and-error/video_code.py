"""Episode 0.3, the code from the video: a pendulum and its small-angle model drift apart."""

from math import pi, sin

g, L, dt = 9.81, 1.0, 0.001          # [m/s^2], [m], [s]
theta = theta_m = 60 * pi / 180      # let go at this angle
w = w_m = 0.0                        # at rest

for k in range(4000):
    w += -(g / L) * sin(theta) * dt  # REALITY: sin(theta)
    theta += w * dt
    w_m += -(g / L) * theta_m * dt   # MODEL: just theta
    theta_m += w_m * dt
    if k % 500 == 499:  # (not on screen)
        print(f"{(k + 1) * dt:.1f} s   real {theta * 180 / pi:6.1f} deg   model {theta_m * 180 / pi:6.1f} deg")  # (not on screen)

# Change a number and run it again:
#   theta = 10 * pi / 180 and theta_m = 10 * pi / 180
#         a small swing: the two stay within half a degree
#   theta = 120 * pi / 180 and theta_m = 120 * pi / 180
#         a large one: they soon have nothing in common
#   L = 4.0    four times as long: both swing at half the speed, and drift apart later
