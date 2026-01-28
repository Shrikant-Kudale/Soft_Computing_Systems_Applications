# Day-28 — Probabilistic Reasoning, Dempster-Shafer Evidence Theory & Bayesian Belief

**Date:** 2026-01-28  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Dempster-Shafer theory assigns mass to subsets of a frame, giving belief and plausibility bounds and combining sources through Dempster's rule. Bayesian networks provide probabilistic inference. We fuse smart-home sensors.

## Mathematical Formulation
$$
Bel(A)=\sum_{B\subseteq A}m(B),\ \ Pl(A)=\sum_{B\cap A\ne\emptyset}m(B)
$$

$$
m_{12}(A)=\frac{1}{1-K}\sum_{B\cap C=A}m_1(B)m_2(C)
$$

$$
K=\sum_{B\cap C=\emptyset}m_1(B)m_2(C)
$$

$$
P(X\mid e)\propto\sum_{h}P(X,h,e)
$$

## Algorithm Walkthrough
1. Define mass functions on {fire, intrusion, normal}.
2. Compute belief and plausibility.
3. Combine sensor evidence.
4. Report conflict K.
5. Cross-check with a small Bayesian network.

## Everyday Real-World Use Cases
- Smoke and fire alarms
- Intrusion detection
- Multi-sensor robotics
- Medical evidence fusion

## Files in this folder
- `README.md`
- `metadata.json`
- `bayesian_belief.py`
- `dempster_shafer.py`
- `sensor_fusion.py`

## Run
```bash
cd Day-28
python bayesian_belief.py
```
Requires `numpy` (matplotlib optional).
