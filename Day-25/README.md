# Day-25 — ANFIS - Adaptive Neuro-Fuzzy Inference Systems

**Date:** 2026-01-25  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
ANFIS is a five-layer network equivalent to a first-order Sugeno FIS. A hybrid rule solves consequent parameters by least squares in the forward pass and tunes membership parameters by gradient descent.

## Mathematical Formulation
$$
O^1_{ij}=\mu_{A_{ij}}(x_i)=\exp\left(-\frac{(x_i-c_{ij})^2}{2s_{ij}^2}\right)
$$

$$
w_k=\prod_i\mu_{A_{i,k}}(x_i),\quad\bar w_k=\frac{w_k}{\sum w}
$$

$$
y=\sum_k\bar w_k\,(p_kx+q_kz+r_k)
$$

$$
\theta^*=\Phi^{+}y,\quad (c,s)\leftarrow(c,s)-\eta\nabla E
$$

## Algorithm Walkthrough
1. Create grid-partition rules.
2. Compute layers 1 to 3.
3. Solve consequents by least squares.
4. Update premise parameters by gradient descent.
5. Track RMSE across epochs.

## Everyday Real-World Use Cases
- Solar-power forecasting
- Load forecasting
- Adaptive appliance control
- System identification

## Files in this folder
- `README.md`
- `metadata.json`
- `solar_samples.csv`
- `anfis.py`
- `solar_forecast_demo.py`

## Run
```bash
cd Day-25
python anfis.py
```
Requires `numpy` (matplotlib optional).
