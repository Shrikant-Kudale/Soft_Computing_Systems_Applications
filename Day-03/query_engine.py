"""Day 03: natural-language fuzzy queries over a product table."""
import csv
from pathlib import Path
import numpy as np
from fuzzy_operations import HEDGES, t_min, s_from_t

DATA = Path(__file__).parent / "phones.csv"


def trap(x, a, b, c, d):
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= a).astype(float))
    right = np.where(d > c, (d - x) / (d - c + 1e-12), (x <= d).astype(float))
    return np.clip(np.minimum(left, right), 0, 1)


TERMS = {
    "cheap": ("price_usd", lambda x: trap(x, 0, 0, 250, 600)),
    "expensive": ("price_usd", lambda x: trap(x, 500, 900, 2000, 2000)),
    "long_battery": ("battery_hours", lambda x: trap(x, 12, 24, 100, 100)),
    "good_camera": ("camera_mp", lambda x: trap(x, 12, 48, 300, 300)),
    "light": ("weight_g", lambda x: trap(x, 0, 0, 150, 220)),
}


def load():
    with open(DATA, newline="") as f:
        return list(csv.DictReader(f))


def score(query, rows):
    """Tokens: [hedge...] term (and|or) ... ; combined left to right."""
    s_max = s_from_t(t_min)
    scores, op, hedges = None, "and", []
    for tok in query.lower().split():
        if tok in ("and", "or"):
            op = tok
        elif tok in HEDGES:
            hedges.append(tok)
        elif tok in TERMS:
            col, mf = TERMS[tok]
            mu = mf(np.array([float(r[col]) for r in rows]))
            for h in reversed(hedges):
                mu = HEDGES[h](mu)
            hedges = []
            if scores is None:
                scores = mu
            else:
                scores = t_min(scores, mu) if op == "and" else s_max(scores, mu)
        else:
            raise ValueError(f"Unknown token: {tok}")
    return scores


if __name__ == "__main__":
    rows = load()
    for q in ["very cheap and somewhat good_camera", "extremely long_battery and not expensive",
              "light or very cheap"]:
        sc = score(q, rows)
        print(f"\nQuery: {q}")
        for i in np.argsort(-sc)[:3]:
            print(f"  {rows[i]['name']:<14s} score={sc[i]:.3f}")
