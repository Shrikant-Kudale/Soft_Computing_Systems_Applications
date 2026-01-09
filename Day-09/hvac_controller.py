"""Day 09: fuzzy inverter-AC controller with a one-day thermal simulation."""
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS
from comfort_index import heat_index

HERE = Path(__file__).parent
fis = MamdaniFIS.from_config(HERE / "hvac_rules.json")


def simulate(weather_csv=HERE / "weather_day.csv", t0=30.0, setpoint=24.0):
    with open(weather_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    t_in, energy, uncomfortable = t0, 0.0, 0
    print(f"{'hour':>4} {'Tout':>5} {'Tin':>5} {'RH':>4} {'occ':>4} | {'rpm':>6} {'fan%':>5}")
    for r in rows:
        t_out, rh, occ = float(r["outdoor_temp_c"]), float(r["humidity_pct"]), float(r["occupancy"])
        out = fis.evaluate({"temp": t_in, "humidity": rh, "occupancy": occ})
        rpm, fan = out["compressor_rpm"], out["fan_speed"]
        # first-order room model, 1 hour step (K/h units are illustrative)
        leak = 0.15 * (t_out - t_in)
        gains = 0.12 * occ
        cooling = 0.0011 * (rpm - 1000.0) * (1.0 if rpm > 1000 else 0.0)
        t_in = t_in + leak + gains - cooling
        energy += (rpm / 6000.0) ** 3 * 2.2          # kWh, cubic power law
        if heat_index(t_in, rh) > heat_index(setpoint + 2, 50):
            uncomfortable += 1
        print(f"{int(r['hour']):4d} {t_out:5.1f} {t_in:5.1f} {rh:4.0f} {occ:4.0f} | {rpm:6.0f} {fan:5.1f}")
    print(f"\nEnergy: {energy:.1f} kWh   Uncomfortable hours: {uncomfortable}")


if __name__ == "__main__":
    simulate()
