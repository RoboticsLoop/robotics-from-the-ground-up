"""Episode 0.3, the code from the video: its worked task as a program, the torque that holds 1 kg at 0.5 m and what a
real motor needs. The video shows it as a formula and a chart, with the same numbers."""

m, r, g = 1.0, 0.5, 9.81                    # [kg], [m], [m/s^2]
m_arm, alpha = 0.3, 5.0                     # the arm [kg], its acceleration [rad/s^2]

hold = m * g * r                            # the first model: hold the mass still
tau = hold + m_arm * g * r / 2              # but the arm has a weight of its own,
tau = tau + (m + m_arm / 3) * r**2 * alpha  # it must also accelerate,
tau = tau / 0.7                             # the gears lose torque,
tau = tau * 1.5                             # and models are wrong: a safety factor

# --- not on screen: the result ---
print(f"to hold it: {hold:.2f} N m; what to ask of the motor and its gearbox: {tau:.1f} N m, {tau / hold:.1f} times as much")

# Change a number and run it again:
#   r = 1.0        twice the distance: twice the torque to hold it, and more than twice to move it
#   m_arm = 1.0    an arm as heavy as its load
#   alpha = 0.0    no hurry: the arm only has to hold still
