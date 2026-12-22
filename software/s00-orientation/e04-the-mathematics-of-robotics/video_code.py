"""Episode 0.4, the code from the video: one arm, one Jacobian, and the fields that use it."""

import numpy as np

L1, L2 = 1.0, 0.7                           # the links of the arm [m]
q1, q2 = np.radians([60, -80])              # the angles of its joints

s1, c1 = np.sin(q1), np.cos(q1)
s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)

J = np.array([[-L1*s1 - L2*s12, -L2*s12],   # calculus: p_dot = J q_dot
              [ L1*c1 + L2*c12,  L2*c12]])
U, S, Vt = np.linalg.svd(J)                 # linear algebra: its stretches
Sigma_q = np.radians(1)**2 * np.eye(2)      # probability: 1 deg of noise
Sigma_p = J @ Sigma_q @ J.T                 #   in the joints, at the hand
q_dot = np.linalg.pinv(J) @ [0.1, 0.0]      # least squares: the joint speeds
                                            #   for a hand at 0.1 m/s
# --- not on screen: the results ---
print("J [m]\n", J.round(3))
print("singular values [m]  ", S.round(3), "  condition number", round(S[0] / S[1], 1))
print("det J, L1 L2 sin(q2) ", round(np.linalg.det(J), 3), round(L1 * L2 * np.sin(q2), 3))
print("noise at the hand    ", (1000 * np.sqrt(np.linalg.eigvalsh(Sigma_p))[::-1]).round(1), "mm")
print("joint speeds         ", np.degrees(q_dot).round(1), "deg/s")

# Change a number and run it again:
#   q1, q2 = np.radians([60, -5])
#         almost straight: one singular value is nearly zero, and the joints have to turn very fast
#   q1, q2 = np.radians([60, -90])
#         a right angle at the elbow: det J has its largest size, L1 L2
#   L1, L2 = 0.7, 0.7
#         two equal links: other stretches, and less noise at the hand
