# Day-16 — Hopfield Networks & Associative Content-Addressable Memory

**Date:** 2026-01-16  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A Hopfield network stores patterns in symmetric Hebbian weights and recalls them by asynchronous updates that descend an energy function. Noisy or partial inputs converge to the nearest stored memory.

## Mathematical Formulation
$$
W=\frac1N\sum_{\mu}\xi^\mu\xi^{\mu T},\quad W_{ii}=0
$$

$$
s_i\leftarrow\mathrm{sign}\left(\sum_jW_{ij}s_j\right)
$$

$$
E(s)=-\frac12 s^TWs
$$

$$
\text{capacity}\approx0.138N
$$

## Algorithm Walkthrough
1. Encode digit bitmaps as bipolar vectors.
2. Compute Hebbian weights.
3. Corrupt a stored pattern with noise.
4. Update neurons asynchronously until stable.
5. Track energy and verify recovery.

## Everyday Real-World Use Cases
- Restoring noisy QR or barcode patterns
- Handwritten digit clean-up
- Associative recall in embedded memory
- Error-correcting codes

## Files in this folder
- `README.md`
- `metadata.json`
- `digit_bitmaps.json`
- `digit_restoration.py`
- `hopfield.py`

## Run
```bash
cd Day-16
python digit_restoration.py
```
Requires `numpy` (matplotlib optional).
