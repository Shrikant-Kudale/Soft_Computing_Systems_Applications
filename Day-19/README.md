# Day-19 — GA Genetic Operators - Crossover, Mutation & Elitism

**Date:** 2026-01-19  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Crossover recombines parents; mutation maintains diversity; elitism preserves the best individuals. Single-point, two-point, uniform, PMX and OX cover binary, real and permutation encodings.

## Mathematical Formulation
$$
c_1=p_1[1{:}k]\,\Vert\,p_2[k{+}1{:}L]
$$

$$
\text{bit-flip: } b_i\leftarrow1-b_i\ \text{w.p. } p_m
$$

$$
x_i'=x_i+\mathcal N(0,\sigma^2)
$$

$$
N_{elite}\ \text{best individuals copied unchanged}
$$

## Algorithm Walkthrough
1. Implement binary crossovers.
2. Implement PMX and OX for permutations.
3. Implement bit-flip, swap and Gaussian mutation.
4. Wrap them in a GA loop with elitism.
5. Demonstrate validity of permutation offspring.

## Everyday Real-World Use Cases
- Delivery routing
- Timetabling
- Hyper-parameter search
- Layout design

## Files in this folder
- `README.md`
- `metadata.json`
- `ga_elitism_demo.py`
- `operators.py`

## Run
```bash
cd Day-19
python ga_elitism_demo.py
```
Requires `numpy` (matplotlib optional).
