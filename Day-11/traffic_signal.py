"""Day 11: adaptive green-time controller for one intersection approach."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS

HERE = Path(__file__).parent
fis = MamdaniFIS.from_config(HERE / "traffic_rules.json")


def simulate(path=HERE / "traffic_counts.csv", fixed_green=30.0, discharge_per_s=0.5):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    q_f = q_a = 0.0
    wait_f = wait_a = 0.0
    print(f"{'cycle':>5} {'arr/min':>8} | {'green(adaptive)':>15} {'queue fixed':>12} {'queue adaptive':>15}")
    for r in rows:
        arrivals = float(r["arrivals_per_min"])
        cycle_s = 90.0
        new = arrivals * cycle_s / 60.0
        q_f += new
        q_a += new
        g_a = fis.evaluate({"queue": min(q_a, 40), "arrival": min(arrivals, 30)})["green"]
        q_f = max(0.0, q_f - fixed_green * discharge_per_s)
        q_a = max(0.0, q_a - g_a * discharge_per_s)
        wait_f += q_f
        wait_a += q_a
        print(f"{int(r['cycle']):5d} {arrivals:8.1f} | {g_a:15.1f} {q_f:12.1f} {q_a:15.1f}")
    print(f"\nCumulative residual queue  fixed={wait_f:.1f}  adaptive={wait_a:.1f}")


if __name__ == "__main__":
    simulate()
