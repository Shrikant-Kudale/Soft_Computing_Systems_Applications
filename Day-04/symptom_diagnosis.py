"""Day 04: medical symptom-to-diagnosis fuzzy relational engine."""
import csv
from pathlib import Path
import numpy as np
from fuzzy_relations import max_min, max_prod

DATA = Path(__file__).parent / "symptom_disease_relation.csv"


def load_relation(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    diseases = rows[0][1:]
    symptoms = [r[0] for r in rows[1:]]
    R = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    return symptoms, diseases, R


def diagnose(patient, symptoms, diseases, R, method="max_min"):
    p = np.array([[patient.get(s, 0.0) for s in symptoms]])
    out = (max_min if method == "max_min" else max_prod)(p, R)[0]
    return [(diseases[i], float(out[i])) for i in np.argsort(-out)]


if __name__ == "__main__":
    symptoms, diseases, R = load_relation()
    patients = {
        "Patient A": {"fever": 0.9, "cough": 0.7, "fatigue": 0.6},
        "Patient B": {"headache": 0.8, "nausea": 0.6, "light_sensitivity": 0.9},
        "Patient C": {"sore_throat": 0.8, "fever": 0.4, "runny_nose": 0.7},
    }
    for name, sym in patients.items():
        print(name, sym)
        for d, s in diagnose(sym, symptoms, diseases, R)[:3]:
            print(f"   {d:<12s} {s:.2f}")
        print("   max-product top:", diagnose(sym, symptoms, diseases, R, "max_prod")[0])
