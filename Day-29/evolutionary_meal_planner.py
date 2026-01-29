"""Day 29: GA meal planner (integer servings per food) with fuzzy macro-closeness scoring."""
import csv
import json
from pathlib import Path
import numpy as np
from fuzzy_calorie_target import calorie_target

HERE = Path(__file__).parent


def load_foods():
    with open(HERE / "foods.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = [r["name"] for r in rows]
    cols = ["kcal", "protein_g", "carbs_g", "fat_g", "cost", "taste", "available"]
    return names, np.array([[float(r[c]) for c in cols] for r in rows])


def gauss_score(x, target, rel_sigma=0.12):
    return float(np.exp(-0.5 * ((x - target) / (rel_sigma * target + 1e-9)) ** 2))


def fitness(servings, F, targets, budget, pref):
    tot = servings @ F[:, :4]
    macro = (0.35 * gauss_score(tot[0], targets["kcal"]) + 0.25 * gauss_score(tot[1], targets["protein"])
             + 0.20 * gauss_score(tot[2], targets["carbs"]) + 0.20 * gauss_score(tot[3], targets["fat"]))
    cost = float(servings @ F[:, 4])
    taste = float((servings * F[:, 5]).sum() / max(servings.sum(), 1))
    variety = float(np.count_nonzero(servings)) / 8.0
    unavailable = float((servings * (1 - F[:, 6])).sum())
    return macro + pref * 0.25 * taste + 0.05 * min(variety, 1.0) - 0.15 * max(0.0, cost - budget) / budget - 2.0 * unavailable


def plan(profile, budget=12.0, pref=1.0, pop=100, gens=250, seed=0):
    names, F = load_foods()
    _, kcal, _ = calorie_target(profile)
    targets = {"kcal": kcal, "protein": 0.25 * kcal / 4, "carbs": 0.50 * kcal / 4, "fat": 0.25 * kcal / 9}
    rng = np.random.default_rng(seed)
    n = len(names)
    P = rng.integers(0, 3, (pop, n)) * (rng.random((pop, n)) < 0.3)
    f = np.array([fitness(x, F, targets, budget, pref) for x in P])
    for _ in range(gens):
        cand = rng.integers(0, pop, (pop, 3))
        par = P[cand[np.arange(pop), np.argmax(f[cand], axis=1)]]
        kids = par.copy()
        for i in range(0, pop - 1, 2):
            sw = rng.random(n) < 0.5
            kids[i], kids[i + 1] = np.where(sw, par[i + 1], par[i]), np.where(sw, par[i], par[i + 1])
        mut = rng.random(kids.shape) < 0.06
        kids = np.clip(np.where(mut, kids + rng.integers(-1, 2, kids.shape), kids), 0, 4)
        kf = np.array([fitness(x, F, targets, budget, pref) for x in kids])
        kids[np.argmin(kf)], kf[np.argmin(kf)] = P[np.argmax(f)], f.max()
        P, f = kids, kf
    best = P[int(np.argmax(f))]
    return names, F, best, targets


if __name__ == "__main__":
    with open(HERE / "user_profiles.json") as f:
        profiles = json.load(f)
    for p in profiles[:2]:
        names, F, best, t = plan(p)
        tot = best @ F[:, :4]
        print(f"\n== {p['name']} (goal {p['goal']}) target {t['kcal']:.0f} kcal ==")
        for i in np.nonzero(best)[0]:
            print(f"  {int(best[i])} x {names[i]}")
        print(f"  totals: {tot[0]:.0f} kcal, P {tot[1]:.0f} g, C {tot[2]:.0f} g, F {tot[3]:.0f} g, cost {best @ F[:, 4]:.2f}")
