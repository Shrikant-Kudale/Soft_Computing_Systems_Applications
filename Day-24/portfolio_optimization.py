"""Day 24: personal portfolio optimisation - NSGA-II risk/return front and DE max-Sharpe."""
import csv
from pathlib import Path
import numpy as np
from nsga2 import nsga2
from differential_evolution import differential_evolution

HERE = Path(__file__).parent


def load():
    with open(HERE / "assets.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = [r["asset"] for r in rows]
    mu = np.array([float(r["expected_return"]) for r in rows])
    sd = np.array([float(r["volatility"]) for r in rows])
    with open(HERE / "correlation.csv", newline="") as f:
        corr = np.array([[float(v) for v in r[1:]] for r in list(csv.reader(f))[1:]])
    cov = corr * np.outer(sd, sd)
    return names, mu, cov


def weights(x):
    x = np.asarray(x, float) + 1e-9
    return x / x.sum()


if __name__ == "__main__":
    names, mu, cov = load()
    risk = lambda w: float(np.sqrt(w @ cov @ w))
    objectives = lambda x: np.array([risk(weights(x)), -float(weights(x) @ mu)])
    X, F = nsga2(objectives, [(0, 1)] * len(mu), pop=80, gens=150)
    order = np.argsort(F[:, 0])
    print(f"Efficient frontier: {len(F)} portfolios")
    print(f"{'risk':>7} {'return':>8}   allocation")
    for k in order[::max(1, len(order) // 6)]:
        w = weights(X[k])
        alloc = ", ".join(f"{n}:{v:.0%}" for n, v in zip(names, w) if v > 0.03)
        print(f"{F[k, 0]:7.3f} {-F[k, 1]:8.3f}   {alloc}")
    rf = 0.03
    sharpe = lambda x: -((weights(x) @ mu - rf) / risk(weights(x)))
    x, fx, _ = differential_evolution(sharpe, [(0, 1)] * len(mu), iters=300)
    w = weights(x)
    print(f"\nDE max-Sharpe portfolio: Sharpe={-fx:.3f}  return={w @ mu:.3f}  risk={risk(w):.3f}")
    print("  weights:", {n: round(float(v), 3) for n, v in zip(names, w)})
