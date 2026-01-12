# Day-12 — Biological vs. Artificial Neurons & Activation Dynamics

**Date:** 2026-01-12  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A McCulloch-Pitts neuron fires when weighted inputs reach a threshold. Hebbian learning strengthens co-active connections, and the perceptron rule converges for linearly separable data (AND, OR) but never for XOR.

## Mathematical Formulation
$$
y=\begin{cases}1&\sum_i w_ix_i\ge\theta\\0&\text{otherwise}\end{cases}
$$

$$
\Delta w_i=\eta\,x_i\,y
$$

$$
w\leftarrow w+\eta\,(t-y)\,x
$$

$$
\text{Novikoff: mistakes}\le (R/\gamma)^2
$$

## Algorithm Walkthrough
1. Implement MP gates with fixed weights.
2. Train Hebbian weights on bipolar patterns.
3. Train a perceptron on AND, OR and XOR.
4. Detect non-convergence for XOR.
5. Solve XOR with a two-layer MP network.

## Everyday Real-World Use Cases
- Simple switching logic in sensors
- Spam keyword detectors (linear)
- Understanding limits of single-layer models
- Neuromorphic gate design

## Files in this folder
- `README.md`
- `metadata.json`
- `linear_separability.py`
- `neurons.py`

## Run
```bash
cd Day-12
python linear_separability.py
```
Requires `numpy` (matplotlib optional).
