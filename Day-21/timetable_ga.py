"""Day 21: university timetable GA (integer encoding: gene = slot * n_rooms + room)."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
DAYS, PERIODS = 5, 6
SLOTS = DAYS * PERIODS


def load():
    with open(HERE / "sessions.csv", newline="") as f:
        sessions = list(csv.DictReader(f))
    with open(HERE / "rooms.csv", newline="") as f:
        rooms = list(csv.DictReader(f))
    return sessions, rooms


def violations(chrom, sessions, rooms):
    R = len(rooms)
    slot, room = chrom // R, chrom % R
    v = {"room_clash": 0, "faculty_clash": 0, "group_clash": 0, "capacity": 0, "fatigue": 0}
    for i in range(len(chrom)):
        if int(sessions[i]["size"]) > int(rooms[room[i]]["capacity"]):
            v["capacity"] += 1
        for j in range(i + 1, len(chrom)):
            if slot[i] == slot[j]:
                v["room_clash"] += int(room[i] == room[j])
                v["faculty_clash"] += int(sessions[i]["faculty"] == sessions[j]["faculty"])
                v["group_clash"] += int(sessions[i]["group"] == sessions[j]["group"])
    for fac in {s["faculty"] for s in sessions}:
        used = sorted(set(int(slot[i]) for i, s in enumerate(sessions) if s["faculty"] == fac))
        run = 1
        for a, b in zip(used, used[1:]):
            same_day = a // PERIODS == b // PERIODS
            run = run + 1 if (b == a + 1 and same_day) else 1
            if run > 2:
                v["fatigue"] += 1
    return v


WEIGHTS = {"room_clash": 10, "faculty_clash": 10, "group_clash": 10, "capacity": 5, "fatigue": 2}


def cost(chrom, sessions, rooms):
    v = violations(chrom, sessions, rooms)
    return sum(WEIGHTS[k] * n for k, n in v.items())


def evolve(sessions, rooms, pop=100, gens=300, seed=0, pm=0.05, n_elite=3):
    rng = np.random.default_rng(seed)
    n, R = len(sessions), len(rooms)
    hi = SLOTS * R
    P = rng.integers(0, hi, (pop, n))
    c = np.array([cost(x, sessions, rooms) for x in P])
    for g in range(gens):
        cand = rng.integers(0, pop, (pop, 3))
        parents = P[cand[np.arange(pop), np.argmin(c[cand], axis=1)]]
        kids = parents.copy()
        for i in range(0, pop - 1, 2):
            mask = rng.random(n) < 0.5
            kids[i], kids[i + 1] = np.where(mask, parents[i + 1], parents[i]), np.where(mask, parents[i], parents[i + 1])
        mut = rng.random(kids.shape) < pm
        kids = np.where(mut, rng.integers(0, hi, kids.shape), kids)
        kc = np.array([cost(x, sessions, rooms) for x in kids])
        e, w = np.argsort(c)[:n_elite], np.argsort(-kc)[:n_elite]
        kids[w], kc[w] = P[e], c[e]
        P, c = kids, kc
        if c.min() == 0:
            break
    b = int(np.argmin(c))
    return P[b], int(c[b]), g + 1


if __name__ == "__main__":
    sessions, rooms = load()
    best, c, gens = evolve(sessions, rooms)
    print(f"Best cost {c} after {gens} generations; violations = {violations(best, sessions, rooms)}")
    names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    for i in np.argsort(best // len(rooms)):
        s, r = divmod(int(best[i]), len(rooms))
        print(f"{names[s // PERIODS]} P{s % PERIODS + 1}  {rooms[r]['room']:<6s} {sessions[i]['course']:<8s} {sessions[i]['faculty']:<10s} {sessions[i]['group']}")
