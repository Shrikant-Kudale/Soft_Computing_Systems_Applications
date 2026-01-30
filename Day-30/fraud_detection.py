"""Day 30: card-transaction fraud alerts from neural pattern score + anomaly + fuzzy rules."""
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS
from nn_scorer import TinyNet

HERE = Path(__file__).parent
FEATS = ["amount", "hour", "distance_home_km", "merchant_risk", "txn_last_hour"]


def load():
    with open(HERE / "transactions.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[k]) for k in FEATS] for r in rows])
    y = np.array([float(r["is_fraud"]) for r in rows])
    return rows, X, y


def mahalanobis(X, ref):
    mu = ref.mean(axis=0)
    cov = np.cov(ref.T) + 1e-6 * np.eye(ref.shape[1])
    inv = np.linalg.inv(cov)
    d = X - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))


if __name__ == "__main__":
    rows, X, y = load()
    idx = np.random.default_rng(1).permutation(len(X))
    cut = int(0.7 * len(X))
    tr, te = idx[:cut], idx[cut:]
    net = TinyNet(X.shape[1], seed=2).fit(X[tr], y[tr], class_weight=5.0)
    ref = X[tr][y[tr] == 0]
    maha = mahalanobis(X[te], ref)
    maha_scaled = np.clip(maha / np.percentile(maha, 99) * 100, 0, 100)
    fis = MamdaniFIS.from_config(HERE / "fraud_rules.json")
    alerts, tp, fp, fn = 0, 0, 0, 0
    for k, i in enumerate(te):
        p = float(net.score(X[i])[0])
        a = fis.evaluate({"pattern": 100 * p, "anomaly": float(maha_scaled[k]),
                          "velocity": float(min(X[i, 4], 10))})["alert"]
        flagged = a >= 55
        alerts += flagged
        tp += int(flagged and y[i] == 1)
        fp += int(flagged and y[i] == 0)
        fn += int((not flagged) and y[i] == 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    print(f"Alerts raised: {alerts}   precision={prec:.2f}   recall={rec:.2f}   (test fraud cases: {int(y[te].sum())})")
