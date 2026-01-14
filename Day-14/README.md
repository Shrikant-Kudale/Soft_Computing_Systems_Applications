# Day-14 — Radial Basis Function Networks (RBFN) & Universal Approximation

**Date:** 2026-01-14  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
An RBFN has Gaussian hidden units centred by K-Means and a linear output layer solved in closed form with the pseudoinverse. It is a universal approximator and is used here for hourly electricity load forecasting.

## Mathematical Formulation
$$
\phi_j(x)=\exp\left(-\frac{\|x-c_j\|^2}{2\sigma^2}\right)
$$

$$
\sigma=\frac{d_{max}}{\sqrt{2K}}
$$

$$
w=\Phi^{+}y=(\Phi^T\Phi)^{-1}\Phi^Ty
$$

## Algorithm Walkthrough
1. Cluster inputs with K-Means.
2. Set shared Gaussian widths.
3. Build the design matrix.
4. Solve output weights via pseudoinverse.
5. Forecast held-out days and report MAPE.

## Everyday Real-World Use Cases
- Utility load forecasting
- Smart-meter demand prediction
- Sensor interpolation
- Function approximation in control

## Files in this folder
- `README.md`
- `metadata.json`
- `hourly_load.csv`
- `load_forecasting.py`
- `rbfn.py`

## Run
```bash
cd Day-14
python load_forecasting.py
```
Requires `numpy` (matplotlib optional).
