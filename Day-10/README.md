# Day-10 — Daily Use Case: Digital Camera Autofocus & Image Stabilization

**Date:** 2026-01-10  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Contrast-detect autofocus maximises image sharpness via gradient energy. A fuzzy controller picks the lens step from sharpness and its trend. Image stabilization maps hand-tremor angular velocity and exposure time to compensation gain.

## Mathematical Formulation
$$
S=\frac1{HW}\sum_{x,y}\left(G_x^2+G_y^2\right)
$$

$$
\Delta p=\mathrm{FIS}\left(S,\ \Delta S\right)
$$

$$
g=\mathrm{FIS}\left(|\omega|,\ t_{exp}\right)
$$

## Algorithm Walkthrough
1. Create a synthetic image and blur it by lens position.
2. Measure gradient-energy sharpness.
3. Use fuzzy rules to choose focus step direction/size.
4. Process gyro samples to compute compensation gain.
5. Report residual blur before and after compensation.

## Everyday Real-World Use Cases
- Smartphone camera autofocus
- Mirrorless camera video AF
- Handheld gimbal-less stabilization
- Document-scanner apps

## Files in this folder
- `README.md`
- `metadata.json`
- `autofocus_rules.json`
- `gyro_samples.csv`
- `stabilization_rules.json`
- `autofocus.py`
- `image_stabilization.py`

## Run
```bash
cd Day-10
python autofocus.py
```
Requires `numpy` (matplotlib optional).
