"""Day 28: tiny Bayesian network (Fire, Burglary -> Alarm -> Call) with exact enumeration."""
from itertools import product

P_FIRE, P_BURGLARY = 0.01, 0.02
P_ALARM = {(True, True): 0.98, (True, False): 0.92, (False, True): 0.85, (False, False): 0.01}
P_CALL = {True: 0.85, False: 0.05}          # neighbour calls given alarm state


def joint(fire, burg, alarm, call):
    p = (P_FIRE if fire else 1 - P_FIRE) * (P_BURGLARY if burg else 1 - P_BURGLARY)
    pa = P_ALARM[(fire, burg)]
    p *= pa if alarm else 1 - pa
    pc = P_CALL[alarm]
    return p * (pc if call else 1 - pc)


def query(target, evidence):
    """target in {'fire','burg'}; evidence: dict with keys among fire, burg, alarm, call."""
    names = ["fire", "burg", "alarm", "call"]
    dist = {True: 0.0, False: 0.0}
    for vals in product([True, False], repeat=4):
        a = dict(zip(names, vals))
        if all(a[k] == v for k, v in evidence.items()):
            dist[a[target]] += joint(*vals)
    z = sum(dist.values())
    return {k: v / z for k, v in dist.items()}


if __name__ == "__main__":
    print("P(fire)                     =", round(query("fire", {})[True], 4))
    print("P(fire | alarm)             =", round(query("fire", {"alarm": True})[True], 4))
    print("P(burglary | alarm)         =", round(query("burg", {"alarm": True})[True], 4))
    print("P(fire | alarm, call)       =", round(query("fire", {"alarm": True, "call": True})[True], 4))
    print("P(burglary | alarm, no fire)=", round(query("burg", {"alarm": True, "fire": False})[True], 4))
