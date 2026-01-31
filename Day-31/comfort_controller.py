"""Day 31: Mamdani comfort controller for HVAC set-back and lighting dimming."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS

fis = MamdaniFIS.from_config(Path(__file__).parent / "campus_comfort_rules.json")


def comfort_actions(temp_c, occupancy_pct, daylight_pct):
    """Returns hvac_level (0-100 % of full capacity) and lighting_level (0-100 %)."""
    return fis.evaluate({"temp": temp_c, "occupancy": occupancy_pct, "daylight": daylight_pct})


if __name__ == "__main__":
    for t, o, d in [(31, 90, 80), (31, 5, 80), (24, 60, 10), (18, 0, 0), (27, 40, 50)]:
        out = comfort_actions(t, o, d)
        print(f"T={t} occ={o}% daylight={d}% -> HVAC {out['hvac_level']:.0f}%  lights {out['lighting_level']:.0f}%")
