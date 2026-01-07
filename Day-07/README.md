# Day-07 — Takagi-Sugeno-Kang (TSK) Fuzzy Models

**Date:** 2026-01-07  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
TSK models replace fuzzy consequents with crisp functions, so no defuzzification integral is needed. Zero-order consequents are constants; first-order consequents are linear. TSK systems are efficient and ideal for non-linear function approximation.

## Mathematical Formulation
$$
R_r:\ \text{IF } x_1 \text{ is } A_{1r}\dots \text{THEN } y_r=p_{r0}+\sum_i p_{ri}x_i
$$

$$
\bar w_r=\frac{w_r}{\sum_k w_k},\quad y=\sum_r\bar w_r\,y_r
$$

$$
\theta^*=\arg\min_\theta\|\Phi\theta-y\|_2^2
$$

## Algorithm Walkthrough
1. Define Gaussian partitions on the input.
2. Compute normalised firing strengths.
3. Evaluate zero-order and first-order outputs.
4. Fit linear consequents with least squares.
5. Benchmark runtime against the Mamdani engine.

## Everyday Real-World Use Cases
- Inverter motor control approximating non-linear maps
- Battery state-of-charge estimators
- Gain-scheduled controllers
- Fast embedded approximators

## Files in this folder
- `README.md`
- `metadata.json`
- `compare_mamdani_sugeno.py`
- `sugeno_fis.py`

## Run
```bash
cd Day-07
python compare_mamdani_sugeno.py
```
Requires `numpy` (matplotlib optional).
