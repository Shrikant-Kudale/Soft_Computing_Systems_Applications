# Soft-Computing-Systems-Daily-Applications

A 31-day sprint (January 1-31, 2026) building soft-computing systems from scratch with NumPy: fuzzy inference, neural networks, evolutionary and swarm optimisation, rough sets, evidence theory and hybrid controllers, each tied to an everyday application.

## Hard vs. Soft Computing
| | Hard computing | Soft computing |
|---|---|---|
| Data | Precise, complete | Noisy, vague, partial |
| Models | Exact analytical | Approximate, learned or rule-based |
| Result | Deterministic, brittle | Robust, graceful degradation |
| Tools | Exact solvers, classical PID | Fuzzy logic, ANN, GA/PSO/ACO, rough sets |

## Mathematical Pillars
1. **Fuzzy logic:** $\mu_A:X\to[0,1]$, t-norms, Mamdani/TSK inference, defuzzification.
2. **Neural computation:** $a=\phi(Wx+b)$, backpropagation, RBF, SOM, Hopfield, ART.
3. **Evolutionary and swarm search:** selection, crossover, mutation; $v\leftarrow wv+c_1r_1(p-x)+c_2r_2(g-x)$; pheromone updates; Pareto dominance.
4. **Uncertainty calculus:** rough approximations $\underline BX,\overline BX$; belief $Bel$ and plausibility $Pl$.
5. **Hybrids:** ANFIS, neuro-genetic, fuzzy-genetic, fuzzy-neural systems.

## Folder Index and 31-Day Roadmap
| Folder | Date | Topic |
|---|---|---|
| Day-01 | 2026-01-01 | [Hard Computing vs. Soft Computing Paradigms](Day-01/README.md) |
| Day-02 | 2026-01-02 | [Crisp Sets vs. Fuzzy Sets & Membership Functions](Day-02/README.md) |
| Day-03 | 2026-01-03 | [Fuzzy Set Operations, T-Norms, S-Norms & Hedges](Day-03/README.md) |
| Day-04 | 2026-01-04 | [Fuzzy Relations, Cartesian Products & Max-Min Composition](Day-04/README.md) |
| Day-05 | 2026-01-05 | [Fuzzification & Defuzzification Techniques](Day-05/README.md) |
| Day-06 | 2026-01-06 | [Mamdani Fuzzy Inference System (FIS) Engine](Day-06/README.md) |
| Day-07 | 2026-01-07 | [Takagi-Sugeno-Kang (TSK) Fuzzy Models](Day-07/README.md) |
| Day-08 | 2026-01-08 | [Daily Use Case: Fuzzy Logic Smart Washing Machine Controller](Day-08/README.md) |
| Day-09 | 2026-01-09 | [Daily Use Case: Smart Home HVAC & Inverter Air Conditioner](Day-09/README.md) |
| Day-10 | 2026-01-10 | [Daily Use Case: Digital Camera Autofocus & Image Stabilization](Day-10/README.md) |
| Day-11 | 2026-01-11 | [Daily Use Case: Intelligent Urban Traffic Signal & ABS Braking](Day-11/README.md) |
| Day-12 | 2026-01-12 | [Biological vs. Artificial Neurons & Activation Dynamics](Day-12/README.md) |
| Day-13 | 2026-01-13 | [Multi-Layer Perceptrons (MLP) & Backpropagation From Scratch](Day-13/README.md) |
| Day-14 | 2026-01-14 | [Radial Basis Function Networks (RBFN) & Universal Approximation](Day-14/README.md) |
| Day-15 | 2026-01-15 | [Kohonen Self-Organizing Maps (SOM) - Unsupervised Topology](Day-15/README.md) |
| Day-16 | 2026-01-16 | [Hopfield Networks & Associative Content-Addressable Memory](Day-16/README.md) |
| Day-17 | 2026-01-17 | [Bidirectional Associative Memory (BAM) & ART1 Clustering](Day-17/README.md) |
| Day-18 | 2026-01-18 | [Genetic Algorithms (GA) - Foundations & Encodings](Day-18/README.md) |
| Day-19 | 2026-01-19 | [GA Genetic Operators - Crossover, Mutation & Elitism](Day-19/README.md) |
| Day-20 | 2026-01-20 | [Daily Use Case: Last-Mile Delivery & TSP Route Optimization with GA](Day-20/README.md) |
| Day-21 | 2026-01-21 | [Daily Use Case: Automated University Timetable & Shift Scheduling with GA](Day-21/README.md) |
| Day-22 | 2026-01-22 | [Particle Swarm Optimization (PSO) - Collective Intelligence](Day-22/README.md) |
| Day-23 | 2026-01-23 | [Ant Colony Optimization (ACO) & Simulated Annealing (SA)](Day-23/README.md) |
| Day-24 | 2026-01-24 | [Differential Evolution (DE) & NSGA-II Multi-Objective Optimization](Day-24/README.md) |
| Day-25 | 2026-01-25 | [ANFIS - Adaptive Neuro-Fuzzy Inference Systems](Day-25/README.md) |
| Day-26 | 2026-01-26 | [Neuro-Genetic & Fuzzy-Genetic Hybrid Systems](Day-26/README.md) |
| Day-27 | 2026-01-27 | [Rough Set Theory - Pawlak Approximations & Attribute Reduction](Day-27/README.md) |
| Day-28 | 2026-01-28 | [Probabilistic Reasoning, Dempster-Shafer Evidence Theory & Bayesian Belief](Day-28/README.md) |
| Day-29 | 2026-01-29 | [Daily Use Case: Personalized Diet, Fitness & Calorie Recommendation Engine](Day-29/README.md) |
| Day-30 | 2026-01-30 | [Daily Use Case: Fuzzy-Neural Credit Scoring & Fraud Detection System](Day-30/README.md) |
| Day-31 | 2026-01-31 | [End-to-End Capstone: Smart Campus Microgrid & Autonomous Building Controller](Day-31/README.md) |

## Layout
- `Day-XX/` each has `README.md`, `metadata.json`, code and data files.
- `softcomp_lib/` shared fuzzy, GA, PSO and ANFIS modules (copies of the day sources).
- `repo_metadata.json` manifest; `backdate_commit_pipeline.py` creates the dated git history.

## Quick start
```bash
pip install -r requirements.txt
cd Day-06 && python tipper_demo.py
```

## Building the git history
```bash
python backdate_commit_pipeline.py     # asks min/max commits per day
git remote add origin <your-repo-url>
git push -u origin main
```
