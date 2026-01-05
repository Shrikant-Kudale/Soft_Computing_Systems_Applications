# Day-05 — Fuzzification & Defuzzification Techniques

**Date:** 2026-01-05  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Fuzzification maps crisp measurements into membership degrees; defuzzification converts an aggregated output fuzzy set into one actionable crisp value. We implement centroid, bisector, mean/smallest/largest of maximum, and weighted average from scratch.

## Mathematical Formulation
$$
z_{COG}=\frac{\int z\,\mu(z)\,dz}{\int \mu(z)\,dz}
$$

$$
\int_{z_{min}}^{z_{bis}}\mu(z)\,dz=\int_{z_{bis}}^{z_{max}}\mu(z)\,dz
$$

$$
z_{MoM}=\frac{1}{|M|}\sum_{z\in M}z,\quad M=\{z:\mu(z)=h\}
$$

$$
z_{WA}=\frac{\sum_k \mu_k\,\bar z_k}{\sum_k\mu_k}
$$

## Algorithm Walkthrough
1. Fuzzify singleton and Gaussian-uncertain readings.
2. Build an aggregated output set from clipped consequents.
3. Apply each defuzzifier on the same set.
4. Compare outputs and discuss sensitivity.
5. Check continuity of each method as inputs vary.

## Everyday Real-World Use Cases
- Converting thermostat fuzzy output into compressor power
- Smoothing brake-pressure commands
- Auto-exposure level selection in cameras
- Dishwasher cycle time output

## Files in this folder
- `README.md`
- `metadata.json`
- `defuzzification.py`
- `fuzzification.py`

## Run
```bash
cd Day-05
python defuzzification.py
```
Requires `numpy` (matplotlib optional).
