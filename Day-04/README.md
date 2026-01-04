# Day-04 — Fuzzy Relations, Cartesian Products & Max-Min Composition

**Date:** 2026-01-04  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A fuzzy relation is a fuzzy set over a Cartesian product. Composition chains relations (symptoms to diseases) through max-min or max-product inference. Equivalence relations are reflexive, symmetric and max-min transitive; tolerance relations drop transitivity.

## Mathematical Formulation
$$
\mu_{A\times B}(x,y)=\min(\mu_A(x),\mu_B(y))
$$

$$
\mu_{R\circ S}(x,z)=\max_y\min\left(\mu_R(x,y),\mu_S(y,z)\right)
$$

$$
\mu_{R\circ S}(x,z)=\max_y\mu_R(x,y)\cdot\mu_S(y,z)
$$

$$
R\ \text{transitive}\iff R\circ R\subseteq R
$$

## Algorithm Walkthrough
1. Build a relation matrix from two fuzzy sets.
2. Implement max-min and max-product composition.
3. Test reflexivity, symmetry and transitivity.
4. Compute the transitive closure to get an equivalence relation.
5. Diagnose a patient via symptom vector composed with symptom-disease relation.

## Everyday Real-World Use Cases
- Pre-screening tools suggesting likely illnesses from symptoms
- Recommending songs from mood-to-genre relations
- Customer-to-product affinity chaining
- Fault diagnosis in appliances

## Files in this folder
- `README.md`
- `metadata.json`
- `symptom_disease_relation.csv`
- `fuzzy_relations.py`
- `symptom_diagnosis.py`

## Run
```bash
cd Day-04
python fuzzy_relations.py
```
Requires `numpy` (matplotlib optional).
