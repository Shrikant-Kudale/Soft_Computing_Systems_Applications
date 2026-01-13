# Day-13 — Multi-Layer Perceptrons (MLP) & Backpropagation From Scratch

**Date:** 2026-01-13  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
MLPs stack layers of non-linear units, trained by backpropagation: the chain rule propagates output error to every weight. Momentum smooths updates and adaptive learning rates speed convergence. We learn the non-linear two-moons boundary.

## Mathematical Formulation
$$
a^{(l)}=\phi\left(W^{(l)}a^{(l-1)}+b^{(l)}\right)
$$

$$
\delta^{(L)}=a^{(L)}-y,\quad \delta^{(l)}=\left(W^{(l+1)T}\delta^{(l+1)}\right)\odot\phi'(z^{(l)})
$$

$$
v\leftarrow\beta v-\eta\nabla_W\mathcal L,\quad W\leftarrow W+v
$$

## Algorithm Walkthrough
1. Initialise weights with Xavier scaling.
2. Forward pass with tanh hidden and sigmoid output.
3. Backward pass via chain rule.
4. Apply momentum and bold-driver learning rate.
5. Evaluate accuracy on the two-moons set.

## Everyday Real-World Use Cases
- Handwriting and signal classification
- Fraud scoring
- Sensor calibration
- Any non-linear regression

## Files in this folder
- `README.md`
- `metadata.json`
- `moons.csv`
- `mlp.py`
- `train_decision_boundary.py`

## Run
```bash
cd Day-13
python mlp.py
```
Requires `numpy` (matplotlib optional).
