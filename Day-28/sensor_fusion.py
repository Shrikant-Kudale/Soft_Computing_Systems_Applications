"""Day 28: smart-home fire / intrusion fusion from heterogeneous sensors."""
from functools import reduce
from dempster_shafer import fs, belief, plausibility, dempster_combine, pignistic

FIRE, INTR, NORM = "fire", "intrusion", "normal"
THETA = fs(FIRE, INTR, NORM)


def smoke_sensor(level):          # 0..1 reading
    return {fs(FIRE): 0.8 * level, fs(NORM): 0.6 * (1 - level), THETA: 1 - 0.8 * level - 0.6 * (1 - level)}


def heat_sensor(level):
    return {fs(FIRE): 0.7 * level, fs(NORM, INTR): 0.5 * (1 - level), THETA: 1 - 0.7 * level - 0.5 * (1 - level)}


def motion_sensor(level):
    return {fs(INTR): 0.75 * level, fs(NORM, FIRE): 0.4 * (1 - level), THETA: 1 - 0.75 * level - 0.4 * (1 - level)}


def door_sensor(open_):
    return {fs(INTR): 0.6, THETA: 0.4} if open_ else {fs(NORM): 0.5, THETA: 0.5}


SCENARIOS = {
    "Cooking smoke (smoke high, heat low)": [smoke_sensor(0.8), heat_sensor(0.2), motion_sensor(0.1), door_sensor(False)],
    "Real fire (smoke + heat)": [smoke_sensor(0.9), heat_sensor(0.9), motion_sensor(0.1), door_sensor(False)],
    "Burglar (door + motion)": [smoke_sensor(0.0), heat_sensor(0.1), motion_sensor(0.9), door_sensor(True)],
    "Quiet night": [smoke_sensor(0.0), heat_sensor(0.0), motion_sensor(0.0), door_sensor(False)],
}

if __name__ == "__main__":
    for name, sensors in SCENARIOS.items():
        m, ks = sensors[0], []
        for s in sensors[1:]:
            m, K = dempster_combine(m, s)
            ks.append(K)
        print(f"\n{name}   (conflict per step: {[round(k, 2) for k in ks]})")
        for h in (FIRE, INTR, NORM):
            A = fs(h)
            print(f"   {h:<10s} Bel={belief(m, A):.3f}  Pl={plausibility(m, A):.3f}")
        bp = pignistic(m)
        print("   decision:", max(bp, key=bp.get), {k: round(v, 3) for k, v in bp.items()})
