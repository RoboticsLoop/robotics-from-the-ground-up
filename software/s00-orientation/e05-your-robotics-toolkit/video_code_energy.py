"""Episode 0.5, the code from the video: a pendulum without friction, and two lines whose order decides whether it keeps its
energy."""

from math import radians, sin

g, L, dt = 9.81, 0.5, 0.02         # [m/s^2], [m], steps of 20 ms [s]
theta, omega = radians(30), 0.0    # let go at 30 degrees, no friction

for k in range(600):               # 12 s
    alpha = -g / L * sin(theta)    # the acceleration
    omega += alpha * dt            # the new speed
    theta += omega * dt            # the new angle
    if k % round(2 / dt) == round(2 / dt) - 1:  # (not on screen)
        from math import cos, degrees  # (not on screen)
        E = ((L * omega)**2 / 2 + g * L * (1 - cos(theta))) / (g * L * (1 - cos(radians(30))))  # (not on screen)
        print(f"{(k + 1) * dt:2.0f} s   {degrees(theta):6.1f} deg   {E:.2f} times the energy of the start")  # (not on screen)

# Change a number and run it again:
#   swap the last two lines of the loop    energy from nowhere: within 5 s it swings to 69 degrees, and after 10 s
#         it goes over the top
#   dt = 0.002 and range(6000)             steps ten times smaller: the energy wobbles ten times less
