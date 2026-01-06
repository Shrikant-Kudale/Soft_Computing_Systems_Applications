"""Mamdani FIS engine: fuzzify -> evaluate rules -> aggregate -> defuzzify.

Configuration is plain JSON (see tipper_rules.json). Rules are strings:
    "service=good and food=great -> tip=high, comment=warm @0.8"
('and' / 'or' may be used (not mixed); '@w' is an optional rule weight.)
"""
import json
import re
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------- membership
def trimf(x, a, b, c):
    x = np.asarray(x, float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= a).astype(float))
    right = np.where(c > b, (c - x) / (c - b + 1e-12), (x <= c).astype(float))
    return np.clip(np.minimum(left, right), 0, 1)


def trapmf(x, a, b, c, d):
    x = np.asarray(x, float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= a).astype(float))
    right = np.where(d > c, (d - x) / (d - c + 1e-12), (x <= d).astype(float))
    return np.clip(np.minimum(left, right), 0, 1)


def gaussmf(x, m, s):
    return np.exp(-0.5 * ((np.asarray(x, float) - m) / s) ** 2)


def gbellmf(x, a, b, c):
    return 1.0 / (1.0 + np.abs((np.asarray(x, float) - c) / a) ** (2 * b))


def sigmf(x, a, c):
    return 1.0 / (1.0 + np.exp(-a * (np.asarray(x, float) - c)))


MF = {"tri": trimf, "trap": trapmf, "gauss": gaussmf, "gbell": gbellmf, "sig": sigmf}


# ---------------------------------------------------------------- defuzzify
def defuzzify(x, mu, method="centroid"):
    x, mu = np.asarray(x, float), np.asarray(mu, float)
    if mu.sum() <= 1e-12:
        return float((x[0] + x[-1]) / 2.0)
    if method == "centroid":
        return float(np.sum(x * mu) / np.sum(mu))
    if method == "bisector":
        c = np.cumsum(mu)
        return float(x[np.searchsorted(c, c[-1] / 2.0)])
    idx = np.where(np.isclose(mu, mu.max()))[0]
    if method == "mom":
        return float(x[idx].mean())
    if method == "som":
        return float(x[idx[0]])
    if method == "lom":
        return float(x[idx[-1]])
    raise ValueError(f"unknown defuzzification method: {method}")


# ---------------------------------------------------------------- variables
class FuzzyVariable:
    def __init__(self, name, universe, terms):
        lo, hi, n = universe
        self.name = name
        self.lo, self.hi = float(lo), float(hi)
        self.x = np.linspace(self.lo, self.hi, int(n))
        self.terms = {k: (v[0], list(v[1])) for k, v in terms.items()}

    def mf(self, term, x):
        kind, params = self.terms[term]
        return MF[kind](x, *params)

    def fuzzify(self, value):
        v = float(np.clip(value, self.lo, self.hi))
        return {t: float(self.mf(t, v)) for t in self.terms}


def parse_rule(text):
    lhs, rhs = [s.strip() for s in text.split("->")]
    weight = 1.0
    if "@" in rhs:
        rhs, w = rhs.split("@")
        weight, rhs = float(w), rhs.strip()
    op = "or" if re.search(r"\s+or\s+", lhs, flags=re.I) else "and"
    conds = [tuple(p.strip().split("=")) for p in re.split(r"\s+(?:and|or)\s+", lhs, flags=re.I)]
    outs = [tuple(p.strip().split("=")) for p in rhs.split(",")]
    return {"if": conds, "op": op, "then": outs, "weight": weight, "text": text}


# ---------------------------------------------------------------- engine
class MamdaniFIS:
    def __init__(self, inputs, outputs, rules, and_op="min", defuzz="centroid"):
        self.inputs, self.outputs = inputs, outputs
        self.rules = [parse_rule(r) if isinstance(r, str) else r for r in rules]
        self.and_op, self.defuzz = and_op, defuzz
        for r in self.rules:
            for v, t in r["if"]:
                assert v in inputs and t in inputs[v].terms, f"bad antecedent {v}={t}"
            for v, t in r["then"]:
                assert v in outputs and t in outputs[v].terms, f"bad consequent {v}={t}"

    @classmethod
    def from_config(cls, cfg):
        if isinstance(cfg, (str, Path)):
            with open(cfg) as f:
                cfg = json.load(f)
        mk = lambda d: {k: FuzzyVariable(k, v["universe"], v["terms"]) for k, v in d.items()}
        return cls(mk(cfg["inputs"]), mk(cfg["outputs"]), cfg["rules"],
                   cfg.get("and_op", "min"), cfg.get("defuzz", "centroid"))

    def fire(self, crisp):
        fuzz = {k: v.fuzzify(crisp[k]) for k, v in self.inputs.items()}
        fired = []
        for r in self.rules:
            degs = [fuzz[v][t] for v, t in r["if"]]
            if r["op"] == "or":
                w = max(degs)
            else:
                w = float(np.prod(degs)) if self.and_op == "prod" else min(degs)
            fired.append((r, w * r["weight"]))
        return fired

    def aggregate(self, crisp):
        fired = self.fire(crisp)
        agg = {k: np.zeros_like(v.x) for k, v in self.outputs.items()}
        for r, w in fired:
            if w <= 0:
                continue
            for v, t in r["then"]:
                agg[v] = np.maximum(agg[v], np.minimum(w, self.outputs[v].mf(t, self.outputs[v].x)))
        return agg, fired

    def evaluate(self, crisp):
        agg, _ = self.aggregate(crisp)
        return {k: defuzzify(self.outputs[k].x, agg[k], self.defuzz) for k in self.outputs}

    def explain(self, crisp, top=5):
        _, fired = self.aggregate(crisp)
        fired = sorted(fired, key=lambda p: -p[1])[:top]
        return [(round(w, 3), r["text"]) for r, w in fired if w > 0]


if __name__ == "__main__":
    fis = MamdaniFIS.from_config(Path(__file__).parent / "tipper_rules.json")
    print(fis.evaluate({"service": 8, "food": 6}))
