# Experiment Findings: Causal Analysis of Cold-Start Onboarding

## 1. Executive Summary

| m_edges | Accuracy | Macro-F1 | Fidelity- |
| :--- | :--- | :--- | :--- |
| 3 | 0.7727 | 0.6833 | 0.2519 |
| 4 | 0.8800 | 0.8455 | 0.1254 |
| 5 | 0.8800 | 0.8685 | 0.1089 |
| 6 | 0.7727 | 0.7528 | 0.0830 |
| 7 | 0.7895 | 0.7957 | 0.0736 |
| 8 | 0.8286 | 0.8203 | 0.0436 |
| 9 | 0.9615 | 0.9597 | 0.0392 |
| 10 | 0.7692 | 0.7667 | 0.0742 |

## 2. Resilience Analysis (Fidelity)

Fidelity analysis shows a change from 0.2519 at $m=3$ to 0.0742 at $m=10$.

## 3. Performance Analysis

The model achieved a peak accuracy of **0.9615**.

Accuracy trend: 0.7727 ($m=3$) -> 0.7692 ($m=10$).

## 4. Causal Mechanism Breakdown

* **Average Homophily Influence:** 0.1000
* **Average Triadic Closure Influence:** 0.0411

On average, **Direct Homophily** is the dominant causal mechanism driving predictions.
