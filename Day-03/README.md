# Day-03 — Fuzzy Set Operations, T-Norms, S-Norms & Hedges

**Date:** 2026-01-03  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Fuzzy union, intersection and complement generalise Boolean operators. T-norms model AND, S-norms (t-conorms) model OR, and linguistic hedges such as 'very' or 'somewhat' modify memberships. We apply them to natural-language product queries.

## Mathematical Formulation
$$
\mu_{A\cap B}=T(\mu_A,\mu_B),\quad \mu_{A\cup B}=S(\mu_A,\mu_B)
$$

$$
T_{min}=\min(a,b),\ T_{prod}=ab,\ T_{bounded}=\max(0,a+b-1)
$$

$$
T_{drastic}(a,b)=\begin{cases}\min(a,b)&\max(a,b)=1\\0&\text{otherwise}\end{cases}
$$

$$
\mathrm{very}(\mu)=\mu^2,\ \mathrm{extremely}(\mu)=\mu^3,\ \mathrm{somewhat}(\mu)=\mu^{0.5}
$$

## Algorithm Walkthrough
1. Implement standard, Yager and Sugeno complements.
2. Implement t-norms and their dual s-norms.
3. Verify De Morgan duality numerically.
4. Define hedge operators as power functions.
5. Parse queries like 'very cheap and somewhat fast' and rank phones.

## Everyday Real-World Use Cases
- Shopping-site search ('fairly cheap, very good camera')
- Voice assistants interpreting vague requests
- Job-matching with soft requirements
- Smart-TV recommendation filters

## Files in this folder
- `README.md`
- `metadata.json`
- `phones.csv`
- `fuzzy_operations.py`
- `query_engine.py`

## Run
```bash
cd Day-03
python fuzzy_operations.py
```
Requires `numpy` (matplotlib optional).
