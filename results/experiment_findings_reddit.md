# Experiment Findings: Reddit Dataset Analysis

## 1. Dataset Overview

The Reddit dataset consists of 232,965 posts from September 2014, with 41 subreddit communities. Node features are 602-dimensional GloVe embeddings.

## 2. Prediction Accuracy Summary

| Method | m=3 | m=5 | m=10 |
| :--- | :--- | :--- | :--- |
| prior | 0.167 | 0.067 | 0.067 |
| attr_centroid | 0.400 | 0.400 | 0.533 |
| knn_attr | 0.533 | 0.567 | 0.567 |
| neighbors | 0.800 | 0.933 | 0.867 |
| hybrid | 0.800 | 1.000 | 0.900 |
| gnn | 0.867 | 0.933 | 0.867 |

## 3. Causal Analysis Summary

* **GNN Accuracy (m=10):** 0.867
* **Structure-Dominant Predictions:** 86.7%
* **Mean Fidelity-:** 0.1142
* **Mean Prediction Confidence:** 0.8611
* **Homophily-Driven Predictions:** 13.3%

## 4. Key Findings

1. **Structure Dominance:** The vast majority of predictions are structure-dominant, indicating that the GNN relies heavily on topological features in the Reddit graph.

2. **High Confidence:** The model achieves high confidence on most predictions, suggesting clear community boundaries in the Reddit network.

3. **Low Fidelity-:** Low fidelity- values indicate resilience - predictions are robust to removal of individual edges.

