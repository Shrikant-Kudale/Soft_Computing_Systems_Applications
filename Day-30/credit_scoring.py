"""Day 30: neural pattern score + fuzzy risk rules for borderline loan applicants."""
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS
from nn_scorer import TinyNet

HERE = Path(__file__).parent
FEATS = ["income_k", "debt_ratio", "history_years", "missed_payments", "loan_amount_k"]


def load():
    with open(HERE / "loan_applications.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[k]) for k in FEATS] for r in rows])
    y = np.array([float(r["default"]) for r in rows])
    return rows, X, y


def decision(risk):
    return "APPROVE" if risk < 35 else ("REVIEW" if risk < 65 else "REJECT")


if __name__ == "__main__":
    rows, X, y = load()
    idx = np.random.default_rng(0).permutation(len(X))
    cut = int(0.75 * len(X))
    tr, te = idx[:cut], idx[cut:]
    net = TinyNet(X.shape[1]).fit(X[tr], y[tr])
    acc = np.mean((net.score(X[te]) >= 0.5) == y[te])
    print(f"Neural pattern scorer test accuracy: {acc:.3f}")
    fis = MamdaniFIS.from_config(HERE / "credit_risk_rules.json")
    counts = {"APPROVE": 0, "REVIEW": 0, "REJECT": 0}
    for i in te:
        p = float(net.score(X[i])[0])
        risk = fis.evaluate({"pattern": 100 * p, "debt": 100 * min(X[i, 1], 1.0),
                             "history": min(X[i, 2], 20.0)})["risk"]
        counts[decision(risk)] += 1
    print("Decisions on held-out applicants:", counts)
    print("\nBorderline examples:")
    for i in te[:6]:
        p = float(net.score(X[i])[0])
        risk = fis.evaluate({"pattern": 100 * p, "debt": 100 * min(X[i, 1], 1.0), "history": min(X[i, 2], 20.0)})["risk"]
        print(f"  {rows[i]['id']}: NN default prob={p:.2f}  fuzzy risk={risk:5.1f} -> {decision(risk)}  (actual default={int(y[i])})")
