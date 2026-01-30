# Day-30 — Daily Use Case: Fuzzy-Neural Credit Scoring & Fraud Detection System

**Date:** 2026-01-30  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
A neural network produces pattern scores from applicant or transaction features; fuzzy rules combine the score with domain variables to give graded risk decisions for borderline cases.

## Mathematical Formulation
$$
p=\sigma\left(W_2\tanh(W_1x+b_1)+b_2\right)
$$

$$
risk=\mathrm{FIS}(p,\ debt\ ratio,\ history)
$$

$$
\text{decision}=\begin{cases}\text{approve}&risk<35\\\text{review}&35\le risk<65\\\text{reject}&risk\ge65\end{cases}
$$

## Algorithm Walkthrough
1. Train a tiny neural scorer.
2. Feed scores into fuzzy risk rules.
3. Classify applicants into approve/review/reject.
4. Score transactions for fraud.
5. Report review-queue sizes.

## Everyday Real-World Use Cases
- Bank loan screening
- Card fraud alerts
- Insurance underwriting
- Buy-now-pay-later approval

## Files in this folder
- `README.md`
- `metadata.json`
- `credit_risk_rules.json`
- `fraud_rules.json`
- `loan_applications.csv`
- `transactions.csv`
- `credit_scoring.py`
- `fraud_detection.py`
- `nn_scorer.py`

## Run
```bash
cd Day-30
python credit_scoring.py
```
Requires `numpy` (matplotlib optional).
