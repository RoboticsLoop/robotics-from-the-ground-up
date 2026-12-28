"""Episode 0.9, the code from the video: a network that learned on one pendulum drives another, thanks to one line."""

from pathlib import Path
from time import sleep

import numpy as np

W1, b1, W2, b2, W3, b3 = np.load(Path(__file__).with_name("policy.npz")).values()


def policy_A(theta, omega):                 # learned on pendulum A: 17,153 numbers
    x = np.array([np.sin(theta), np.cos(theta), omega / 5.0])
    return 2.0 * (np.tanh(np.tanh(x @ W1 + b1) @ W2 + b2) @ W3 + b3)[0]


m_A, L_A = 1.0, 0.5                         # pendulum A [kg], [m]
m, L, b, g = 2.0, 1.0, 0.113, 9.81          # pendulum B, its friction [N m s/rad]
tau_max, dt = 8.0, 0.01                     # B's weak motor [N m], one tick [s]
theta, omega = 0.01, 0.0                    # hanging down, almost still

for k in range(800):
    ask = (m * L) / (m_A * L_A) * policy_A(theta, omega * np.sqrt(L / L_A))
    tau = np.clip(ask, -tau_max, tau_max)
    omega += (tau - b * omega - m * g * L * np.sin(theta)) / (m * L**2) * dt
    theta += omega * dt
    sleep(dt)                               # wait one tick
    if k % 50 == 49: print(f"{(k + 1) * dt:4.1f} s   {np.degrees(theta):6.1f} deg")  # (not on screen)

# Change a number and run it again:
#   ask = policy_A(theta, omega)
#         the network without the line: the ball never comes up
#   m, L, b, g = 3.0, 2.0, 0.48, 9.81 and tau_max, dt = 24.0, 0.01
#         a pendulum of 2 m: the same line brings it up, too
#   m, L, b, g = 2.0, 1.0, 2.26, 9.81
#         twenty times the friction: now the motor is too weak, and the line can't help
