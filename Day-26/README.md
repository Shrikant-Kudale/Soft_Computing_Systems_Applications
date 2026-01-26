# Day-26 — Neuro-Genetic & Fuzzy-Genetic Hybrid Systems

**Date:** 2026-01-26  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
GAs can evolve neural-network architecture and weights without gradients, and prune redundant fuzzy rules by selecting a rule subset that balances accuracy and compactness.

## Mathematical Formulation
$$
F_{NN}=\mathrm{Acc}(\theta,h)-\lambda h
$$

$$
F_{rules}=-\mathrm{MSE}(R_{sel})-\lambda|R_{sel}|
$$

$$
\hat y=\frac{\sum_{r\in R_{sel}}w_r(x)c_r}{\sum_{r\in R_{sel}}w_r(x)}
$$

## Algorithm Walkthrough
1. Encode hidden size and weights in a chromosome.
2. Evaluate accuracy minus complexity.
3. Evolve with tournament and elitism.
4. Encode rule subset as a bit mask.
5. Compare full vs pruned rule base.

## Everyday Real-World Use Cases
- Embedded models with tight memory
- Interpretable controllers
- Automated model design
- Edge-AI compression

## Files in this folder
- `README.md`
- `metadata.json`
- `fuzzy_rule_pruning.py`
- `neuro_genetic.py`

## Run
```bash
cd Day-26
python fuzzy_rule_pruning.py
```
Requires `numpy` (matplotlib optional).
