# Day-27 — Rough Set Theory - Pawlak Approximations & Attribute Reduction

**Date:** 2026-01-27  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Rough sets describe uncertainty by lower and upper approximations of a concept given indiscernibility. Reducts are minimal attribute subsets preserving classification power.

## Mathematical Formulation
$$
[x]_B=\{y:\forall a\in B,\ a(x)=a(y)\}
$$

$$
\underline BX=\{x:[x]_B\subseteq X\},\ \overline BX=\{x:[x]_B\cap X\ne\emptyset\}
$$

$$
\alpha_B(X)=\frac{|\underline BX|}{|\overline BX|},\quad\gamma_B(D)=\frac{|POS_B(D)|}{|U|}
$$

$$
M_{ij}=\{a:a(x_i)\ne a(x_j)\}
$$

## Algorithm Walkthrough
1. Group objects into equivalence classes.
2. Compute approximations and accuracy.
3. Compute dependency degree.
4. Build the discernibility matrix.
5. Find reducts and the core.

## Everyday Real-World Use Cases
- Medical feature selection
- Data cleaning
- Rule induction
- Sensor-set minimisation

## Files in this folder
- `README.md`
- `metadata.json`
- `patients_decision_table.csv`
- `feature_selection.py`
- `rough_sets.py`

## Run
```bash
cd Day-27
python feature_selection.py
```
Requires `numpy` (matplotlib optional).
