# Experiment Findings: Causal Analysis of Cold-Start Onboarding (sbm_baseline)

## 1. Executive Summary

| m_edges | Accuracy | Macro-F1 | Fidelity- |
| :--- | :--- | :--- | :--- |
| 3 | 0.8889 | 0.8963 | 0.2397 |
| 4 | 0.9333 | 0.9521 | 0.1122 |
| 5 | 0.9286 | 0.9221 | 0.1092 |
| 6 | 0.9375 | 0.9077 | 0.0918 |
| 7 | 0.9375 | 0.9327 | 0.0933 |
| 8 | 0.9375 | 0.9328 | 0.0405 |
| 9 | 1.0000 | 1.0000 | 0.0245 |
| 10 | 0.9500 | 0.9522 | 0.0189 |

## 2. Resilience Analysis (Fidelity)

The network demonstrates a clear transition from structural fragility to resilience. At low connectivity ($m=3$), the prediction is highly sensitive to specific edges (Fidelity > 10%), whereas at high connectivity ($m=10$), the topology becomes robust.

## 3. Performance Analysis

The model achieved a peak accuracy of **1.0000**.

Accuracy trend: 0.8889 ($m=3$) -> 0.9500 ($m=10$).

## 4. Causal Mechanism Breakdown

* **Average Homophily Influence:** 0.0913
* **Average Triadic Closure Influence:** 0.0832

On average, **Direct Homophily** is the dominant causal mechanism driving predictions.
