# Day-15 — Kohonen Self-Organizing Maps (SOM) - Unsupervised Topology

**Date:** 2026-01-15  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A SOM maps high-dimensional data onto a 2-D grid using competitive learning: the best-matching unit and its neighbours move toward each sample with decaying learning rate and neighbourhood radius. U-Matrix shows cluster borders.

## Mathematical Formulation
$$
c=\arg\min_j\|x-w_j\|
$$

$$
w_j\leftarrow w_j+\alpha(t)\,h_{cj}(t)\,(x-w_j)
$$

$$
h_{cj}=\exp\left(-\frac{\|r_c-r_j\|^2}{2\sigma(t)^2}\right)
$$

$$
U_j=\frac1{|N_j|}\sum_{k\in N_j}\|w_j-w_k\|
$$

## Algorithm Walkthrough
1. Normalise customer features.
2. Initialise grid weights from data samples.
3. Train with decaying alpha and sigma.
4. Compute the U-Matrix.
5. Assign customers to BMUs and summarise segments.

## Everyday Real-World Use Cases
- Retail customer segmentation
- Telecom usage profiling
- Music/playlist clustering
- Anomaly visualisation

## Files in this folder
- `README.md`
- `metadata.json`
- `customers.csv`
- `customer_segmentation.py`
- `som.py`

## Run
```bash
cd Day-15
python customer_segmentation.py
```
Requires `numpy` (matplotlib optional).
