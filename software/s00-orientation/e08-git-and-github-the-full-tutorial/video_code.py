"""Episode 0.8, the code from the video: Algorithm 0.2, a file's three-way merge."""


def matches(O, X):
    """The longest common subsequence of O and X, as {line of O: line of X}."""
    n, m = len(O), len(X)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in reversed(range(n)):
        for j in reversed(range(m)):
            best[i][j] = (best[i + 1][j + 1] + 1 if O[i] == X[j]
                          else max(best[i + 1][j], best[i][j + 1]))
    pairs, i, j = {}, 0, 0
    while i < n and j < m:
        if O[i] == X[j]:
            pairs[i], i, j = j, i + 1, j + 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def merge3(O, A, B):
    """O: the common ancestor, A: our version, B: their version, as lists of lines."""
    in_A, in_B = matches(O, A), matches(O, B)
    chunks, o, a, b = [], 0, 0, 0
    for i in [i for i in in_A if i in in_B] + [len(O)]:   # lines that both sides kept
        j, k = in_A.get(i, len(A)), in_B.get(i, len(B))
        chunks += [(O[o:i], A[a:j], B[b:k]), (O[i:i + 1], A[j:j + 1], B[k:k + 1])]
        o, a, b = i + 1, j + 1, k + 1
    merged = []
    for o_i, a_i, b_i in chunks:
        if a_i == b_i:                             # nobody changed it, or both alike
            merged += a_i
        elif a_i == o_i:                           # only they changed it
            merged += b_i
        elif b_i == o_i:                           # only we changed it
            merged += a_i
        else:                                      # a person decides
            merged += ["<<<<<<<", *a_i, "|||||||", *o_i, "=======", *b_i, ">>>>>>>"]
    return merged


if __name__ == "__main__":
    O = ["link_1: 0.30", "link_2: 0.25", "rate: 100", "kp: 40", "kd: 4", "speed: 1.0"]
    A = ["link_1: 0.30", "link_2: 0.30", "rate: 100", "kp: 40", "kd: 4", "speed: 1.5"]
    B = ["link_1: 0.30", "link_2: 0.25", "rate: 100", "kp: 60", "kd: 4", "speed: 0.8"]
    print("\n".join(merge3(O, A, B)))

# Change a number and run it again:
#   B = ["link_1: 0.30", "link_2: 0.25", "rate: 100", "kp: 60", "kd: 4", "speed: 1.5"]
#       both sides chose the same speed: no conflict
#   B = ["link_1: 0.30", "link_2: 0.25", "rate: 200", "kp: 40", "kd: 4", "speed: 1.0"]
#       rate stands beside link_2, which we changed: a conflict, although the two
#       changes have nothing to do with each other
