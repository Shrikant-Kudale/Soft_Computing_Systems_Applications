"""Day 07: runtime and accuracy of Mamdani vs. first-order Sugeno on one function."""
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS, FuzzyVariable
from sugeno_fis import SugenoFIS

target = lambda x: np.sin(x) + 0.3 * np.cos(3 * x)
xs = np.linspace(0, 2 * np.pi, 120)
ys = target(xs)

k = 7
centers = np.linspace(0, 2 * np.pi, k)
step = centers[1] - centers[0]
x_var = FuzzyVariable("x", (0, 2 * np.pi, 400), {f"A{i}": ("gauss", [c, 0.6 * step]) for i, c in enumerate(centers)})
y_levels = np.linspace(-1.4, 1.4, k)
y_var = FuzzyVariable("y", (-1.6, 1.6, 400), {f"B{i}": ("gauss", [v, 0.25]) for i, v in enumerate(y_levels)})
# consequent label = nearest output level of the target at that centre
rules = []
for i, c in enumerate(centers):
    j = int(np.argmin(np.abs(y_levels - target(c))))
    rules.append(f"x=A{i} -> y=B{j}")
mam = MamdaniFIS({"x": x_var}, {"y": y_var}, rules)
sug = SugenoFIS(centers, np.full(k, 0.6 * step), order=1).fit(xs, ys)

t0 = time.perf_counter()
ym = np.array([mam.evaluate({"x": v})["y"] for v in xs])
t_m = time.perf_counter() - t0
t0 = time.perf_counter()
ysug = sug.predict(xs)
t_s = time.perf_counter() - t0

print(f"Mamdani : RMSE={np.sqrt(np.mean((ym - ys) ** 2)):.4f}  time={t_m * 1e3:.2f} ms")
print(f"Sugeno-1: RMSE={np.sqrt(np.mean((ysug - ys) ** 2)):.4f}  time={t_s * 1e3:.2f} ms")
print("Sugeno avoids the defuzzification integral and fits linear consequents in closed form.")
