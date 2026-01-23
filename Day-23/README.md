# Day-23 — Ant Colony Optimization (ACO) & Simulated Annealing (SA)

**Date:** 2026-01-23  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
ACO builds tours probabilistically from pheromone and heuristic desirability; pheromone evaporates and is reinforced on good tours. SA accepts worse moves with Metropolis probability that decreases with temperature. Both route warehouse pickers.

## Mathematical Formulation
$$
p_{ij}=\frac{\tau_{ij}^\alpha\eta_{ij}^\beta}{\sum_k\tau_{ik}^\alpha\eta_{ik}^\beta}
$$

$$
\tau_{ij}\leftarrow(1-\rho)\tau_{ij}+\sum_a\frac{Q}{L_a}
$$

$$
P(\text{accept})=\min\left(1,e^{-\Delta E/T}\right)
$$

## Algorithm Walkthrough
1. Compute Manhattan distances between bins.
2. Construct ant tours.
3. Evaporate and deposit pheromone.
4. Run SA with 2-opt moves.
5. Insert a new order and re-optimise dynamically.

## Everyday Real-World Use Cases
- Warehouse order picking
- Dynamic vehicle routing
- Network routing
- Circuit board drilling

## Files in this folder
- `README.md`
- `metadata.json`
- `warehouse_picks.csv`
- `aco_vrp.py`
- `dynamic_reroute.py`
- `simulated_annealing.py`

## Run
```bash
cd Day-23
python aco_vrp.py
```
Requires `numpy` (matplotlib optional).
