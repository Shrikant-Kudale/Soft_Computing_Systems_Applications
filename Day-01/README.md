# Day-01 — Hard Computing vs. Soft Computing Paradigms

**Date:** 2026-01-01  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Hard computing demands exact models and crisp thresholds; soft computing exploits tolerance for imprecision, uncertainty, partial truth and approximation to obtain tractable, robust and low-cost solutions. Today's benchmark compares a brittle threshold fan controller with a fuzzy controller on noisy temperature readings.

## Mathematical Formulation
$$
u_{hard}(T)=\begin{cases}100 & T\ge 28\\ 50 & 24\le T<28\\ 0 & T<24\end{cases}
$$

$$
u_{fuzzy}(T)=\frac{\sum_i \mu_i(T)\,c_i}{\sum_i \mu_i(T)}
$$

$$
\mathrm{MAE}=\frac1N\sum_{k=1}^{N}\left|u(\tilde T_k)-u^*(T_k)\right|
$$

## Algorithm Walkthrough
1. Load noisy sensor readings (measured vs. true temperature).
2. Apply crisp threshold rules and observe jumps at boundaries.
3. Fuzzify temperature into cool / warm / hot sets.
4. Compute fan speed by weighted average of rule consequents.
5. Sweep noise levels and compare mean absolute error.

## Everyday Real-World Use Cases
- Room fans and air conditioners that must not chatter around a set-point
- Washing machines reading noisy turbidity sensors
- Phone brightness control under flickering light
- Cooking appliances with drifting temperature probes

## Files in this folder
- `README.md`
- `metadata.json`
- `paradigm_comparison.md`
- `sensor_readings.csv`
- `hard_vs_soft.py`

## Run
```bash
cd Day-01
python hard_vs_soft.py
```
Requires `numpy` (matplotlib optional).
