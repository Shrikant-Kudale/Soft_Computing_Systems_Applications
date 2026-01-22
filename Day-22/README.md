# Day-22 — Particle Swarm Optimization (PSO) - Collective Intelligence

**Date:** 2026-01-22  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Particles move through the search space attracted to their personal best and the swarm best. Inertia decay balances exploration and exploitation; the constriction factor guarantees convergence.

## Mathematical Formulation
$$
v\leftarrow wv+c_1r_1(p_{best}-x)+c_2r_2(g_{best}-x)
$$

$$
x\leftarrow x+v
$$

$$
\chi=\frac{2}{\left|2-\varphi-\sqrt{\varphi^2-4\varphi}\right|},\ \varphi=c_1+c_2>4
$$

## Algorithm Walkthrough
1. Initialise positions and velocities.
2. Evaluate fitness and update bests.
3. Update velocities with inertia or constriction.
4. Clamp to bounds.
5. Test on Rastrigin, Ackley and Himmelblau.

## Everyday Real-World Use Cases
- Tuning controller gains
- Antenna design
- Hyper-parameter optimisation
- Energy dispatch

## Files in this folder
- `README.md`
- `metadata.json`
- `benchmarks.py`
- `pso.py`
- `pso_demo.py`

## Run
```bash
cd Day-22
python benchmarks.py
```
Requires `numpy` (matplotlib optional).
