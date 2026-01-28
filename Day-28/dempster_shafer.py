"""Day 28: Dempster-Shafer evidence theory."""
from itertools import product


def fs(*items):
    return frozenset(items)


def belief(m, A):
    return sum(v for B, v in m.items() if B <= A)


def plausibility(m, A):
    return sum(v for B, v in m.items() if B & A)


def commonality(m, A):
    return sum(v for B, v in m.items() if A <= B)


def dempster_combine(m1, m2):
    """Returns (combined mass, conflict K). Raises if K == 1 (total conflict)."""
    out, K = {}, 0.0
    for (B, v1), (C, v2) in product(m1.items(), m2.items()):
        inter = B & C
        if inter:
            out[inter] = out.get(inter, 0.0) + v1 * v2
        else:
            K += v1 * v2
    if K >= 1.0 - 1e-12:
        raise ValueError("total conflict - sources cannot be combined")
    return {A: v / (1.0 - K) for A, v in out.items()}, K


def yager_combine(m1, m2, frame):
    """Yager's rule: conflict is assigned to ignorance (the whole frame)."""
    out, K = {}, 0.0
    for (B, v1), (C, v2) in product(m1.items(), m2.items()):
        inter = B & C
        if inter:
            out[inter] = out.get(inter, 0.0) + v1 * v2
        else:
            K += v1 * v2
    out[frame] = out.get(frame, 0.0) + K
    return out, K


def pignistic(m):
    """Betting probability BetP(x) = sum_{A contains x} m(A)/|A|."""
    p = {}
    for A, v in m.items():
        for x in A:
            p[x] = p.get(x, 0.0) + v / len(A)
    return p


if __name__ == "__main__":
    theta = fs("fire", "intrusion", "normal")
    m1 = {fs("fire"): 0.6, fs("fire", "intrusion"): 0.2, theta: 0.2}
    m2 = {fs("fire"): 0.5, fs("normal"): 0.3, theta: 0.2}
    m, K = dempster_combine(m1, m2)
    print("conflict K =", round(K, 3))
    for A in (fs("fire"), fs("intrusion"), fs("normal")):
        print(sorted(A), "Bel =", round(belief(m, A), 3), "Pl =", round(plausibility(m, A), 3))
