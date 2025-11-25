# Experiment Findings: Causal Analysis of Cold-Start Onboarding

## 1. Executive Summary

| m_edges | Accuracy | Macro-F1 | Fidelity- |
| :--- | :--- | :--- | :--- |
| 3 | 0.8387 | 0.8437 | 0.1998 |
| 4 | 0.8000 | 0.7912 | 0.1411 |
| 5 | 0.9000 | 0.9003 | 0.1334 |
| 6 | 0.8276 | 0.8283 | 0.0599 |
| 7 | 0.9091 | 0.9074 | 0.0618 |
| 8 | 0.7500 | 0.7131 | 0.0877 |
| 9 | 0.9259 | 0.9249 | 0.0319 |
| 10 | 0.9630 | 0.9659 | 0.0275 |

## 2. Resilience Analysis (Fidelity)

The network demonstrates a clear transition from structural fragility to resilience. At low connectivity ($m=3$), the prediction is highly sensitive to specific edges (Fidelity > 10%), whereas at high connectivity ($m=10$), the topology becomes robust.

## 3. Performance Analysis

The model achieved a peak accuracy of **0.9630**.

Accuracy trend: 0.8387 ($m=3$) -> 0.9630 ($m=10$).

## 4. Causal Mechanism Breakdown

* **Average Homophily Influence:** 0.0929
* **Average Triadic Closure Influence:** 0.0565

On average, **Direct Homophily** is the dominant causal mechanism driving predictions.
