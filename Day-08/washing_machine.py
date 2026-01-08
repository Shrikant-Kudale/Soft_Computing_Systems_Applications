"""Day 08: fuzzy smart washing machine controller (uses the shared Mamdani engine)."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS

HERE = Path(__file__).parent
fis = MamdaniFIS.from_config(HERE / "washing_rules.json")


def run_scenarios(path=HERE / "laundry_scenarios.csv"):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{'load':<22}{'dirt':>6}{'fabric':>8}{'kg':>5} | {'min':>6}{'degC':>7}{'rpm':>7}")
    for r in rows:
        inp = {"dirt": float(r["dirt"]), "fabric": float(r["fabric_delicacy"]), "load": float(r["load_kg"])}
        out = fis.evaluate(inp)
        print(f"{r['label']:<22}{inp['dirt']:6.0f}{inp['fabric']:8.1f}{inp['load']:5.1f} | "
              f"{out['wash_time']:6.1f}{out['water_temp']:7.1f}{out['spin_rpm']:7.0f}")


if __name__ == "__main__":
    run_scenarios()
    print("\nWhy was 'heavily soiled cotton' treated that way?")
    for w, text in fis.explain({"dirt": 90, "fabric": 2, "load": 5}, top=4):
        print(f"  {w:5.2f}  {text}")
