# Day-31 — End-to-End Capstone: Smart Campus Microgrid & Autonomous Building Controller

**Date:** 2026-01-31  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
The capstone combines ANFIS solar and load forecasting, Mamdani comfort control for HVAC and lighting, and PSO battery dispatch to minimise the daily energy bill.

## Mathematical Formulation
$$
\hat P_{pv}=\mathrm{ANFIS}_1(h,cloud),\ \ \hat P_{load}=\mathrm{ANFIS}_2(h,T)
$$

$$
P_{load}'=P_{load}\cdot\left(1-\frac{u_{save}}{100}\right)
$$

$$
\min_{b}\sum_t\pi_t\left(P_{load,t}-P_{pv,t}+b_t\right)^+\quad\text{s.t. } SoC_t\in[0.1,0.95]
$$

## Algorithm Walkthrough
1. Train two ANFIS forecasters.
2. Predict 24 h of PV and load.
3. Run Mamdani comfort rules for HVAC and lighting.
4. Optimise battery power with PSO.
5. Report cost with and without the battery.

## Everyday Real-World Use Cases
- University campuses
- Smart buildings
- Community microgrids
- Industrial energy management

## Files in this folder
- `README.md`
- `metadata.json`
- `campus_comfort_rules.json`
- `campus_day.csv`
- `campus_history.csv`
- `anfis_forecaster.py`
- `campus_main.py`
- `comfort_controller.py`
- `pso_dispatch.py`

## Run
```bash
cd Day-31
python anfis_forecaster.py
```
Requires `numpy` (matplotlib optional).
