# Day-24 — Differential Evolution (DE) & NSGA-II Multi-Objective Optimization

**Date:** 2026-01-24  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
DE builds trial vectors from scaled differences of population members. NSGA-II ranks solutions by Pareto dominance and crowding distance. We optimise portfolio risk versus return.

## Mathematical Formulation
$$
v=x_{r1}+F(x_{r2}-x_{r3})
$$

$$
u_j=\begin{cases}v_j&r_j\le CR\ \text{or}\ j=j_{rand}\\x_j&\text{otherwise}\end{cases}
$$

$$
a\prec b\iff\forall i\,f_i(a)\le f_i(b)\wedge\exists i\,f_i(a)<f_i(b)
$$

$$
d_i=\sum_m\frac{f_m^{i+1}-f_m^{i-1}}{f_m^{max}-f_m^{min}}
$$

## Algorithm Walkthrough
1. Implement DE/rand/1/bin.
2. Implement fast non-dominated sorting.
3. Compute crowding distances.
4. Evolve weight vectors with SBX and polynomial mutation.
5. Extract the efficient frontier.

## Everyday Real-World Use Cases
- Personal investment planning
- Engineering trade-offs
- Product design cost vs quality
- Energy mix planning

## Files in this folder
- `README.md`
- `metadata.json`
- `assets.csv`
- `correlation.csv`
- `differential_evolution.py`
- `nsga2.py`
- `portfolio_optimization.py`

## Run
```bash
cd Day-24
python differential_evolution.py
```
Requires `numpy` (matplotlib optional).
