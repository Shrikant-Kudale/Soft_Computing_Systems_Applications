"""Day 29: fuzzy controller that adjusts daily calorie target from age, activity and goal."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS

HERE = Path(__file__).parent
fis = MamdaniFIS.from_config(HERE / "calorie_rules.json")


def mifflin(weight_kg, height_cm, age, sex):
    return 10 * weight_kg + 6.25 * height_cm - 5 * age + (5 if sex == "M" else -161)


def calorie_target(profile):
    bmr = mifflin(profile["weight_kg"], profile["height_cm"], profile["age"], profile["sex"])
    adj = fis.evaluate({"age": profile["age"], "activity": profile["activity"], "goal": profile["goal"]})["factor"]
    tdee = bmr * (1.2 + 0.06 * profile["activity"])
    return bmr, tdee * (1.0 + adj / 100.0), adj


if __name__ == "__main__":
    with open(HERE / "user_profiles.json") as f:
        profiles = json.load(f)
    for p in profiles:
        bmr, target, adj = calorie_target(p)
        print(f"{p['name']:<8} BMR={bmr:6.0f}  fuzzy adjustment={adj:+6.1f}%  target={target:6.0f} kcal")
