"""Day 27: rough-set feature selection and rule extraction on noisy patient records."""
from pathlib import Path
from collections import Counter
from rough_sets import DecisionTable

if __name__ == "__main__":
    t = DecisionTable.from_csv(Path(__file__).parent / "patients_decision_table.csv", "flu")
    print(f"{len(t.rows)} patients, condition attributes: {t.C}")
    for a in t.C:
        rest = [x for x in t.C if x != a]
        print(f"  drop {a:<12s}: gamma = {t.dependency(rest):.3f}")
    reducts = t.reducts()
    best = min(reducts, key=len)
    print("\nMinimal reduct:", best, " gamma =", round(t.dependency(best), 3))
    print("\nDecision rules from the minimal reduct (certain rules only):")
    pos = t.positive_region(best)
    seen = Counter()
    for i in sorted(pos):
        key = tuple(t.rows[i][a] for a in best) + (t.rows[i][t.d],)
        seen[key] += 1
    for key, n in seen.most_common(8):
        cond = " AND ".join(f"{a}={v}" for a, v in zip(best, key[:-1]))
        print(f"  IF {cond} THEN flu={key[-1]}   (support {n})")
