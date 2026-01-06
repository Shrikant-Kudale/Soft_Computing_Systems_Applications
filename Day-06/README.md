# Day-06 — Mamdani Fuzzy Inference System (FIS) Engine

**Date:** 2026-01-06  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
The Mamdani FIS runs four stages: fuzzify inputs, evaluate IF-THEN rules with t-norms, aggregate clipped consequents using max, and defuzzify. The engine here is JSON-configurable and is reused by later days through softcomp_lib.

## Mathematical Formulation
$$
w_r=T\left(\mu_{A_{1r}}(x_1),\dots,\mu_{A_{nr}}(x_n)\right)
$$

$$
\mu_{C'_r}(y)=\min\left(w_r,\mu_{C_r}(y)\right)
$$

$$
\mu_{agg}(y)=\max_r\mu_{C'_r}(y)
$$

$$
y^*=\frac{\int y\,\mu_{agg}(y)dy}{\int\mu_{agg}(y)dy}
$$

## Algorithm Walkthrough
1. Declare linguistic variables and membership functions in JSON.
2. Parse rules like 'service=good and food=great -> tip=high'.
3. Compute rule firing strengths.
4. Aggregate clipped consequents.
5. Defuzzify each output variable.

## Everyday Real-World Use Cases
- Restaurant tip advisor (demo)
- Any appliance controller with expert rules
- Water heater temperature regulation
- Industrial process control

## Files in this folder
- `README.md`
- `metadata.json`
- `tipper_rules.json`
- `mamdani_engine.py`
- `tipper_demo.py`

## Run
```bash
cd Day-06
python tipper_demo.py
```
Requires `numpy` (matplotlib optional).
