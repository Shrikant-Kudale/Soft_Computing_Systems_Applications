# Day-20 — Daily Use Case: Last-Mile Delivery & TSP Route Optimization with GA

**Date:** 2026-01-20  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A courier must visit customers within time windows and return to the depot. A permutation GA with order crossover and swap mutation minimises distance plus lateness penalties and is compared to nearest-neighbour.

## Mathematical Formulation
$$
L(\pi)=\sum_{i=0}^{n}d(\pi_i,\pi_{i+1})
$$

$$
a_i=\max(t_{i-1}+s_{i-1}+\tau_{i-1,i},\,e_i)
$$

$$
F(\pi)=L(\pi)+\lambda\sum_i\max(0,a_i-l_i)
$$

## Algorithm Walkthrough
1. Load deliveries with time windows.
2. Encode routes as permutations.
3. Evaluate distance and lateness.
4. Evolve with OX, swap mutation, elitism.
5. Compare with nearest-neighbour baseline.

## Everyday Real-World Use Cases
- Grocery and parcel delivery
- Meal-delivery riders
- Field-service visits
- School-bus routing

## Files in this folder
- `README.md`
- `metadata.json`
- `deliveries.csv`
- `delivery_ga.py`

## Run
```bash
cd Day-20
python delivery_ga.py
```
Requires `numpy` (matplotlib optional).
