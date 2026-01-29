# Day-29 — Daily Use Case: Personalized Diet, Fitness & Calorie Recommendation Engine

**Date:** 2026-01-29  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A fuzzy controller sets the calorie target from age, activity and goal; an evolutionary planner selects servings to match macros, budget, availability and taste.

## Mathematical Formulation
$$
K_{target}=K_{base}+\mathrm{FIS}(age,act,goal)
$$

$$
s_m=\exp\left(-\frac{(m-m^*)^2}{2\sigma_m^2}\right)
$$

$$
F=\sum_m w_ms_m+\lambda_t\cdot taste-\lambda_c\max(0,cost-B)
$$

## Algorithm Walkthrough
1. Compute the calorie adjustment via fuzzy rules.
2. Load foods and mark availability.
3. Encode integer servings per food.
4. Score macro closeness with Gaussian memberships.
5. Evolve and print the best meal plan.

## Everyday Real-World Use Cases
- Diet and fitness apps
- Hospital meal planning
- School meal budgeting
- Athlete nutrition

## Files in this folder
- `README.md`
- `metadata.json`
- `calorie_rules.json`
- `foods.csv`
- `user_profiles.json`
- `evolutionary_meal_planner.py`
- `fuzzy_calorie_target.py`

## Run
```bash
cd Day-29
python evolutionary_meal_planner.py
```
Requires `numpy` (matplotlib optional).
