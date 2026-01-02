# Day-02 — Crisp Sets vs. Fuzzy Sets & Membership Functions

**Date:** 2026-01-02  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A crisp set has a binary characteristic function, while a fuzzy set assigns each element a membership degree in [0,1]. We implement triangular, trapezoidal, Gaussian, generalized bell and sigmoidal membership functions together with support, core, height, alpha-cuts and normality tests.

## Mathematical Formulation
$$
\mu_A:X\to[0,1],\quad A=\{(x,\mu_A(x))\}
$$

$$
\mathrm{supp}(A)=\{x:\mu_A(x)>0\},\ \ \mathrm{core}(A)=\{x:\mu_A(x)=1\}
$$

$$
A_\alpha=\{x:\mu_A(x)\ge\alpha\},\quad h(A)=\sup_x\mu_A(x)
$$

$$
\mu_{bell}(x)=\frac{1}{1+\left|\frac{x-c}{a}\right|^{2b}},\quad \mu_{sig}(x)=\frac{1}{1+e^{-a(x-c)}}
$$

## Algorithm Walkthrough
1. Define the universe of discourse on a dense grid.
2. Implement each parametric membership function with vectorised NumPy.
3. Wrap them in a FuzzySet class.
4. Compute support, core, height, alpha-cuts and normality.
5. Print a property table for 'comfortable temperature'.

## Everyday Real-World Use Cases
- Defining 'warm' room temperature for thermostats
- 'Tall' or 'fast' linguistic terms in voice assistants
- Age groups ('young', 'middle-aged') in recommender systems
- Sensor-signal interpretation in smart appliances

## Files in this folder
- `README.md`
- `metadata.json`
- `membership_functions.py`
- `set_properties.py`

## Run
```bash
cd Day-02
python membership_functions.py
```
Requires `numpy` (matplotlib optional).
