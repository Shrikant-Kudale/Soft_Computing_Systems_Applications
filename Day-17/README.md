# Day-17 — Bidirectional Associative Memory (BAM) & ART1 Clustering

**Date:** 2026-01-17  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
BAM stores hetero-associative pairs and recalls in both directions via resonance. ART1 clusters binary vectors with a vigilance parameter, learning new categories without erasing old ones, which resolves the stability-plasticity dilemma.

## Mathematical Formulation
$$
M=\sum_k X_k^TY_k
$$

$$
Y\leftarrow\mathrm{sgn}(XM),\quad X\leftarrow\mathrm{sgn}(YM^T)
$$

$$
T_j=\frac{|I\wedge w_j|}{\beta+|w_j|},\quad \frac{|I\wedge w_j|}{|I|}\ge\rho
$$

$$
w_J^{new}=I\wedge w_J^{old}
$$

## Algorithm Walkthrough
1. Build BAM weight matrix from bipolar pairs.
2. Recall forward and backward until stable.
3. Present binary grocery baskets to ART1.
4. Search categories by choice function and vigilance test.
5. Compare cluster counts for several vigilance values.

## Everyday Real-World Use Cases
- Name-to-phone associative lookups
- Market-basket clustering
- Online learning of sensor categories
- Stable incremental clustering

## Files in this folder
- `README.md`
- `metadata.json`
- `grocery_baskets.csv`
- `art1.py`
- `bam.py`

## Run
```bash
cd Day-17
python art1.py
```
Requires `numpy` (matplotlib optional).
