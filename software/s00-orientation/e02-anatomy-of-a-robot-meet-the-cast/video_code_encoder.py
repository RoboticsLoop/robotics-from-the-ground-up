"""Episode 0.2, the code from the video: count an encoder's steps from its two signals, A and B. The video shows the three
lines inside the loop, and draws the table as a picture, with the states in the order 00, 10, 11, 01."""

# --- not on screen: the disc turns 8 states forward, then 3 backward ---
forward = [(1, 0), (1, 1), (0, 1), (0, 0)]
signals = forward + forward + [(0, 1), (1, 1), (1, 0)]

# --- on screen ---
E = 0                       # both bits changed: it missed a state, an error
table = [[ 0, -1, +1,  E],  # last state 00, new state 00, 01, 10 or 11
         [+1,  0,  E, -1],  # 01
         [-1,  E,  0, +1],  # 10
         [ E, +1, -1,  0]]  # 11

count, last = 0, 0
for A, B in signals:        # on every change of A or B:
    new = 2 * A + B
    count += table[last][new]
    last = new

# --- not on screen: the result, on the video's disc with 24 slots ---
print(f"count = {count}: {count} of 96 states per turn, so the shaft stands at {360 * count / 96:.2f} deg")

# Change a number and run it again:
#   forward = [(0, 1), (1, 1), (1, 0), (0, 0)]
#         the other way around: the count goes down
#   signals = forward * 24    one whole turn of the disc: 96 counts, 360 degrees
