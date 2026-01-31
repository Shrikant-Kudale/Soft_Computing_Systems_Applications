"""Day 31: PSO battery dispatch minimising daily energy cost (24 hourly power set-points)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.pso import pso

CAP_KWH, P_MAX, SOC0, SOC_MIN, SOC_MAX, EFF = 200.0, 50.0, 100.0, 20.0, 190.0, 0.92


def simulate(b, net_load, tariff):
    """b[t] > 0 discharge (kW), b[t] < 0 charge. Returns cost, SoC trace, violation."""
    soc, cost, viol, trace = SOC0, 0.0, 0.0, []
    for t in range(len(b)):
        p = float(np.clip(b[t], -P_MAX, P_MAX))
        soc -= p / EFF if p > 0 else p * EFF
        viol += max(0.0, SOC_MIN - soc) + max(0.0, soc - SOC_MAX)
        grid = max(net_load[t] - p, 0.0)
        cost += tariff[t] * grid
        trace.append(soc)
    viol += abs(soc - SOC0) * 0.2                          # end the day with a similar SoC
    return cost, np.array(trace), viol


def optimise(net_load, tariff, seed=0):
    f = lambda b: simulate(b, net_load, tariff)[0]
    pen = lambda b: 50.0 * simulate(b, net_load, tariff)[2]
    best, fbest, hist = pso(f, [(-P_MAX, P_MAX)] * 24, n_particles=60, iters=250, seed=seed, penalty=pen)
    return best, hist


if __name__ == "__main__":
    h = np.arange(24)
    load = 60 + 40 * np.exp(-0.5 * ((h - 14) / 4) ** 2)
    pv = 70 * np.maximum(np.sin(np.pi * (h - 6) / 12), 0)
    tariff = np.where((h >= 17) & (h <= 21), 0.30, np.where(h < 6, 0.08, 0.15))
    net = load - pv
    b, _ = optimise(net, tariff)
    c0 = simulate(np.zeros(24), net, tariff)[0]
    c1, soc, v = simulate(b, net, tariff)
    print(f"No battery: {c0:.2f}   PSO dispatch: {c1:.2f}   (SoC violation {v:.2f})")
