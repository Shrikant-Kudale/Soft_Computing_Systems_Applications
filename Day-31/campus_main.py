"""Day 31 capstone: smart campus microgrid & autonomous building controller."""
import csv
from pathlib import Path
import numpy as np
from anfis_forecaster import train_forecasters, forecast_day
from comfort_controller import comfort_actions
from pso_dispatch import optimise, simulate

HERE = Path(__file__).parent


def load_day():
    with open(HERE / "campus_day.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    A = lambda k: np.array([float(r[k]) for r in rows])
    return A("cloud_cover"), A("temp_c"), A("occupancy_pct"), A("daylight_pct"), A("tariff")


if __name__ == "__main__":
    cloud, temp, occ, daylight, tariff = load_day()
    print("1) Training ANFIS forecasters ...")
    pv_model, load_model = train_forecasters()
    pv, base_load = forecast_day(pv_model, load_model, cloud, temp)

    print("2) Applying Mamdani comfort control ...")
    hvac, light = [], []
    for t in range(24):
        a = comfort_actions(temp[t], occ[t], daylight[t])
        hvac.append(a["hvac_level"])
        light.append(a["lighting_level"])
    scale = 0.55 + 0.35 * (np.array(hvac) / 100.0) + 0.10 * (np.array(light) / 100.0)
    load = base_load * scale
    saving = 100 * (1 - load.sum() / base_load.sum())
    print(f"   Comfort-aware control reduces forecast energy by {saving:.1f}%")

    print("3) PSO battery dispatch ...")
    net = load - pv
    b, _ = optimise(net, tariff)
    cost_none = simulate(np.zeros(24), net, tariff)[0]
    cost_bat, soc, viol = simulate(b, net, tariff)
    cost_raw = simulate(np.zeros(24), base_load - pv, tariff)[0]

    print(f"\nDaily cost  - no controls, no battery : {cost_raw:8.2f}")
    print(f"Daily cost  - comfort control only    : {cost_none:8.2f}")
    print(f"Daily cost  - control + PSO battery   : {cost_bat:8.2f}   (SoC violation {viol:.2f})")
    print("\nhour  PV   load  HVAC%  battery_kW  SoC")
    for t in range(24):
        print(f"{t:4d} {pv[t]:5.1f} {load[t]:5.1f} {hvac[t]:5.0f} {b[t]:10.1f} {soc[t]:6.1f}")
