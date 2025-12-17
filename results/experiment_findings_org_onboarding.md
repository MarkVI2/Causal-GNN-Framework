# Experiment Findings: Causal Analysis of Cold-Start Onboarding (org_onboarding)

## 1. Executive Summary

| m_edges | Accuracy | Macro-F1 | Fidelity- |
| :--- | :--- | :--- | :--- |
| 3 | 0.9167 | 0.9200 | 0.1363 |
| 4 | 0.9333 | 0.9048 | 0.0864 |
| 5 | 0.8000 | 0.7810 | 0.1113 |
| 6 | 1.0000 | 1.0000 | 0.0347 |
| 7 | 1.0000 | 1.0000 | 0.0384 |
| 8 | 0.7500 | 0.7676 | 0.0925 |
| 9 | 0.7778 | 0.7580 | 0.0596 |
| 10 | 0.9375 | 0.9200 | 0.0357 |

## 2. Resilience Analysis (Fidelity)

The network demonstrates a clear transition from structural fragility to resilience. At low connectivity ($m=3$), the prediction is highly sensitive to specific edges (Fidelity > 10%), whereas at high connectivity ($m=10$), the topology becomes robust.

## 3. Performance Analysis

The model achieved a peak accuracy of **1.0000**.

Accuracy trend: 0.9167 ($m=3$) -> 0.9375 ($m=10$).

## 4. Causal Mechanism Breakdown

* **Average Homophily Influence:** 0.0744
* **Average Triadic Closure Influence:** 0.0457

On average, **Direct Homophily** is the dominant causal mechanism driving predictions.
