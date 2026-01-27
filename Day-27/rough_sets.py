"""Day 27: Pawlak rough sets - approximations, dependency, discernibility matrix, reducts."""
import csv
import itertools
from collections import defaultdict
from pathlib import Path


class DecisionTable:
    def __init__(self, rows, condition_attrs, decision_attr):
        self.rows, self.C, self.d = rows, list(condition_attrs), decision_attr

    @classmethod
    def from_csv(cls, path, decision_attr, id_attr="id"):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        attrs = [k for k in rows[0] if k not in (decision_attr, id_attr)]
        return cls(rows, attrs, decision_attr)

    def partition(self, attrs):
        classes = defaultdict(set)
        for i, r in enumerate(self.rows):
            classes[tuple(r[a] for a in attrs)].add(i)
        return list(classes.values())

    def concept(self, value):
        return {i for i, r in enumerate(self.rows) if r[self.d] == value}

    def lower(self, attrs, X):
        return set().union(*[c for c in self.partition(attrs) if c <= X]) if X else set()

    def upper(self, attrs, X):
        out = set()
        for c in self.partition(attrs):
            if c & X:
                out |= c
        return out

    def accuracy(self, attrs, X):
        up = self.upper(attrs, X)
        return len(self.lower(attrs, X)) / len(up) if up else 1.0

    def positive_region(self, attrs):
        pos = set()
        for v in {r[self.d] for r in self.rows}:
            pos |= self.lower(attrs, self.concept(v))
        return pos

    def dependency(self, attrs):
        return len(self.positive_region(attrs)) / len(self.rows)

    def discernibility_matrix(self):
        M = {}
        for i, j in itertools.combinations(range(len(self.rows)), 2):
            if self.rows[i][self.d] != self.rows[j][self.d]:
                M[(i, j)] = {a for a in self.C if self.rows[i][a] != self.rows[j][a]}
        return M

    def reducts(self):
        full = self.dependency(self.C)
        found = []
        for k in range(1, len(self.C) + 1):
            for sub in itertools.combinations(self.C, k):
                if any(set(r) <= set(sub) for r in found):
                    continue
                if abs(self.dependency(sub) - full) < 1e-12:
                    found.append(sub)
        return found

    def core(self):
        reds = self.reducts()
        return set.intersection(*[set(r) for r in reds]) if reds else set()


if __name__ == "__main__":
    t = DecisionTable.from_csv(Path(__file__).parent / "patients_decision_table.csv", "flu")
    X = t.concept("yes")
    print("Flu=yes objects:", len(X))
    print("lower:", len(t.lower(t.C, X)), "upper:", len(t.upper(t.C, X)), "accuracy:", round(t.accuracy(t.C, X), 3))
    print("gamma(C) =", round(t.dependency(t.C), 3))
    print("reducts:", t.reducts(), " core:", t.core())
