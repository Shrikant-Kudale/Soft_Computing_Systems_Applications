# Day-08 — Daily Use Case: Fuzzy Logic Smart Washing Machine Controller

**Date:** 2026-01-08  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A smart washing machine senses dirtiness (turbidity), fabric delicacy and load weight, then selects wash time, water temperature and spin speed. Fuzzy rules capture laundry expertise without a precise physical model.

## Mathematical Formulation
$$
\text{Inputs: } d\in[0,100],\ f\in[0,10],\ m\in[0,6]\,\mathrm{kg}
$$

$$
\text{Outputs: } t_{wash},\ T_{water},\ \omega_{spin}
$$

$$
y^*_k=\mathrm{COG}\left(\max_r\min(w_r,\mu_{C_{rk}})\right)
$$

## Algorithm Walkthrough
1. Load washing_rules.json.
2. Evaluate scenarios from laundry_scenarios.csv.
3. Print cycle settings for each load.
4. Inspect rule firing for one case.
5. Tweak membership functions to personalise.

## Everyday Real-World Use Cases
- Front-loading and top-loading washing machines
- Dishwashers with turbidity sensors
- Dryers with moisture sensing
- Laundromat energy optimisation

## Files in this folder
- `README.md`
- `metadata.json`
- `laundry_scenarios.csv`
- `washing_rules.json`
- `washing_machine.py`

## Run
```bash
cd Day-08
python washing_machine.py
```
Requires `numpy` (matplotlib optional).
