"""Episode 0.6, the code from the video: one joint of an arm, followed through the fields of physics."""

import numpy as np

m, L, g = 4.0, 0.6, 9.81            # a 4 kg box on a 0.6 m link
N, k, R = 100, 0.05, 0.5            # gear ratio; motor: N m/A, ohm
R_th, T_air = 8.5, 25.0             # copper to air: K/W, and deg C
EI = 2978                           # stiffness of the link, N m^2

tau = m * g * L                     # mechanics: the load's torque
tau_m = tau / N                     # gears: what the motor holds
I = tau_m / k                       # magnetism: the current
P = I**2 * R                        # electricity: heat in the copper
T = T_air + P * R_th                # heat: how warm it gets
sag = m * g * L**3 / (3 * EI)       # materials: the link bends
f = np.sqrt(g / sag) / (2 * np.pi)  # vibrations: and it rings
# --- not on screen: the results ---
print(f"torque of the load   {tau:6.1f} N m")
print(f"torque of the motor  {tau_m:6.3f} N m")
print(f"current              {I:6.2f} A")
print(f"heat in the copper   {P:6.1f} W     (and no work at all: the box doesn't move)")
print(f"winding              {T:6.0f} deg C")
print(f"sag of the link      {1000 * sag:6.2f} mm")
print(f"it rings at          {f:6.1f} Hz")

# Change a number and run it again:
#   m, L, g = 8.0, 0.6, 9.81
#         twice the load: twice the current, and four times the heat, far too much for a motor
#   m, L, g = 4.0, 1.2, 9.81
#         a link twice as long: twice the torque, but eight times the sag
#   N, k, R = 200, 0.05, 0.5
#         twice the gear ratio: a quarter of the heat (but half the speed, and a rotor that feels four times as heavy)
