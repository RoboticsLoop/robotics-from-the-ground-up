"""Episode 0.5, the code from the video: four cells of a notebook, a library in each, and one question: how long does a full
swing of a pendulum take? Paste them into Jupyter one by one, or run the file: it goes on when you close the figure."""

# Cell 1, SymPy: the equation of motion, from the energy
import sympy as sp

t, m, g, L = sp.symbols("t m g L", positive=True)
theta = sp.Function("theta")(t)
v = L * theta.diff(t)
E = m * v**2 / 2 - m * g * L * sp.cos(theta)
sp.solve(E.diff(t), theta.diff(t, 2))[0]
print("theta'' =", sp.solve(E.diff(t), theta.diff(t, 2))[0])  # (not on screen)


# Cell 2, NumPy: 179 pendulums, let go at 1, 2, ... 179 degrees
import numpy as np

g, L, dt = 9.81, 0.5, 0.0001
start = np.radians(np.arange(1, 180))
theta, omega = start.copy(), np.zeros(179)
T, down = np.zeros(179), np.ones(179, bool)

for k in range(15000):
    omega -= g / L * np.sin(theta) * dt
    theta += omega * dt
    down &= theta > 0       # still on its first way down?
    T[down] += 4 * dt       # a full swing: four times that


# Cell 3, Matplotlib: the time of a swing against the angle
import matplotlib.pyplot as plt

plt.style.use("dark_background")
plt.plot(np.degrees(start), T)
plt.xlabel("let go at [deg]")
plt.ylabel("one full swing [s]")
plt.show()


# Cell 4, SciPy: the exact formula has an elliptic integral
from scipy.special import ellipk

exact = 4 * np.sqrt(L / g) * ellipk(np.sin(start / 2)**2)
error = 100 * np.abs(T / exact - 1).max()
print(f"largest error: {error:.2f} %")

# --- not on screen: the numbers that the video reads off the curve ---
for d in (10, 90, 179):
    print(f"let go at {d:3d} deg: {T[d - 1]:.3f} s, {T[d - 1] / T[0]:.2f} times a small swing")

# Change a number and run it again:
#   dt = 0.001 and range(1500)     steps ten times as long: the error is ten times as large
#   L = 2.0 and range(30000)       four times the length: every swing takes twice the time
