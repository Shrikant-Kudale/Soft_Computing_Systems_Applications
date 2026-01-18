# Day-18 — Genetic Algorithms (GA) - Foundations & Encodings

**Date:** 2026-01-18  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A GA evolves a population of chromosomes using selection, crossover and mutation. Binary, real-valued and permutation encodings suit different problems. Fitness scaling and selection operators control selection pressure.

## Mathematical Formulation
$$
x=x_{min}+\frac{x_{max}-x_{min}}{2^L-1}\sum_{i}b_i2^{i}
$$

$$
p_i=\frac{f_i}{\sum_jf_j}
$$

$$
f'=af+b,\ \ \text{with}\ \ f'_{avg}=f_{avg},\ f'_{max}=c\,f_{avg}
$$

$$
p_i^{rank}=\frac{2-s}{N}+\frac{2\,r_i(s-1)}{N(N-1)}
$$

## Algorithm Walkthrough
1. Decode binary and real chromosomes.
2. Generate permutation chromosomes.
3. Apply linear, sigma and rank fitness scaling.
4. Implement roulette, tournament and rank selection.
5. Measure selection pressure experimentally.

## Everyday Real-World Use Cases
- Parameter tuning of appliances
- Route and schedule encodings
- Design optimisation
- Feature selection

## Files in this folder
- `README.md`
- `metadata.json`
- `chromosome_encodings.py`
- `selection.py`
- `selection_benchmark.py`

## Run
```bash
cd Day-18
python chromosome_encodings.py
```
Requires `numpy` (matplotlib optional).
