"""Day 06: restaurant tip advisor built on the Mamdani engine."""
from pathlib import Path
from mamdani_engine import MamdaniFIS

fis = MamdaniFIS.from_config(Path(__file__).parent / "tipper_rules.json")

for service, food in [(1, 2), (5, 5), (8, 6), (9.5, 9.5), (3, 9)]:
    out = fis.evaluate({"service": service, "food": food})
    print(f"service={service:>4}, food={food:>4} -> tip = {out['tip']:.1f}%")

print("\nRules fired for service=8, food=6:")
for w, text in fis.explain({"service": 8, "food": 6}):
    print(f"  {w:5.2f}  {text}")

print("\nDefuzzifier comparison for service=8, food=6:")
for m in ("centroid", "bisector", "mom", "som", "lom"):
    fis.defuzz = m
    print(f"  {m:9s}: {fis.evaluate({'service': 8, 'food': 6})['tip']:.2f}")
