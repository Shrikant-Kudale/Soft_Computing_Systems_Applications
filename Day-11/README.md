# Day-11 — Daily Use Case: Intelligent Urban Traffic Signal & ABS Braking

**Date:** 2026-01-11  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Adaptive traffic lights extend green time using queue length and arrival rate. A fuzzy ABS controller regulates brake pressure from wheel slip and wheel acceleration, avoiding wheel lock on a quarter-car model.

## Mathematical Formulation
$$
g=\mathrm{FIS}(q,\lambda)
$$

$$
\kappa=\frac{v-\omega R}{v}
$$

$$
\mu(\kappa)=\sin\left(1.6\arctan(12\kappa)\right)
$$

$$
I\dot\omega=R\mu N-T_b,\quad m\dot v=-\mu N
$$

## Algorithm Walkthrough
1. Build a green-extension fuzzy controller.
2. Simulate four signal cycles with real counts.
3. Model a quarter-car with a tire-slip curve.
4. Run fuzzy ABS versus locked-wheel braking.
5. Compare stopping distances.

## Everyday Real-World Use Cases
- City traffic signals
- Cars with ABS
- Motorcycle ABS
- Rail wheel-slide protection

## Files in this folder
- `README.md`
- `metadata.json`
- `abs_rules.json`
- `traffic_counts.csv`
- `traffic_rules.json`
- `abs_braking.py`
- `traffic_signal.py`

## Run
```bash
cd Day-11
python abs_braking.py
```
Requires `numpy` (matplotlib optional).
