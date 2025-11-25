# Experiment Findings: Causal Analysis of Cold-Start Onboarding

## 1. Executive Summary

| m_edges | Accuracy | Macro-F1 | Fidelity- |
<<<<<<< Updated upstream
| :------ | :------- | :------- | :-------- |

<<<<<<< Updated upstream | 3 | 0.9091 | 0.8894 | 0.2068 | | 4 | 0.8000 | 0.7925
| 0.1304 | | 5 | 0.9200 | 0.9303 | 0.0684 | | 6 | 0.8182 | 0.8159 | 0.0853 | | 7
| 0.8947 | 0.8806 | 0.0561 | | 8 | 0.8286 | 0.8259 | 0.0938 | | 9 | 0.7308 |
0.6871 | 0.0873 | | 10 | 0.8846 | 0.8556 | 0.0370 | ======= | 3 | 0.8000 |
0.8333 | 0.1352 | | 4 | 0.7500 | 0.7778 | 0.1903 | | 5 | 0.6667 | 0.6267 |
0.1282 | | 6 | 0.4286 | 0.4333 | 0.2231 | | 7 | 1.0000 | 1.0000 | 0.2012 | | 8 |
0.8750 | 0.6000 | 0.0618 | | 9 | 0.8333 | 0.8333 | 0.0610 | | 10 | 0.8889 |
0.7333 | 0.0323 |

> > > > > > > Stashed changes
=======
| :--- | :--- | :--- | :--- |
| 3 | 0.8000 | 0.8333 | 0.1352 |
| 4 | 0.7500 | 0.7778 | 0.1903 |
| 5 | 0.6667 | 0.6267 | 0.1282 |
| 6 | 0.4286 | 0.4333 | 0.2231 |
| 7 | 1.0000 | 1.0000 | 0.2012 |
| 8 | 0.8750 | 0.6000 | 0.0618 |
| 9 | 0.8333 | 0.8333 | 0.0610 |
| 10 | 0.8889 | 0.7333 | 0.0323 |
>>>>>>> Stashed changes

## 2. Resilience Analysis (Fidelity)

The network demonstrates a clear transition from structural fragility to
resilience. At low connectivity ($m=3$), the prediction is highly sensitive to
specific edges (Fidelity > 10%), whereas at high connectivity ($m=10$), the
topology becomes robust.

## 3. Performance Analysis

<<<<<<< Updated upstream
The model achieved a peak accuracy of **0.9630**.
=======
The model achieved a peak accuracy of **1.0000**.
>>>>>>> Stashed changes

Accuracy trend: 0.8000 ($m=3$) -> 0.8889 ($m=10$).

## 4. Causal Mechanism Breakdown

<<<<<<< Updated upstream
- **Average Homophily Influence:** 0.0929
- **Average Triadic Closure Influence:** 0.0565
=======
* **Average Homophily Influence:** 0.1291
* **Average Triadic Closure Influence:** 0.0113
>>>>>>> Stashed changes

On average, **Direct Homophily** is the dominant causal mechanism driving
predictions.
