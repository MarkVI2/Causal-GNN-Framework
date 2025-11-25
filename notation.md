# Notation and Symbol Reference

This document standardizes the notation used throughout the codebase and report.

## Graph and Clusters

- $G = (V, E)$: Undirected graph with node set $V$ and edge set $E$
- $k$: Number of clusters (communities)
- $\mathcal{C} = \{C_1, \dots, C_k\}$: Partition of $V$ into $k$ clusters
- $n = |V|$: Number of nodes

## Newcomer

- $u^*$: Newcomer node to be onboarded
- $\mathbf{a}(u^*) = (a_1, \dots, a_k)$: Affinity vector (probabilities of $u^*$
  belonging to each cluster)
- $A(u^*)$: Attribute vector of $u^*$
- $N(u^*)$: Set of observed neighbors (edges) of $u^*$

## Information Regimes

- R0: Prior only (no info)
- R1: Attributes only
- R2: First $m$ observed edges only
- R3: Hybrid (attributes + early edges)
- R4: Graph Learning (attributes + early edges + learned structure)

## Prediction Algorithms

- Prior: Assign to largest cluster
- Centroid: Assign to cluster with closest centroid in attribute space
- $k$-NN: Assign by majority among $k$ nearest neighbors in attribute space
- Neighbor Majority: Assign by majority among observed neighbors
- Hybrid: Prefer neighbor-majority if it disagrees with centroid
- GraphSAGE: Inductive GNN predicting affinity vector $\mathbf{a}(u^*)$ based on
  attributes and graph structure

## Perturbation

- $Q$: Modularity of the graph
- $\Delta Q = Q_{\text{after}} - Q_{\text{before}}$: Change in modularity after
  onboarding

## Datasets

- SBM Baseline: Synthetic, homogeneous clusters
- Org Onboarding: Synthetic, heterogeneous clusters (departments)

## Misc

- $d$: Attribute vector dimension
- $p_{\text{in}}$: Intra-cluster edge probability
- $p_{\text{out}}$: Inter-cluster edge probability

---

Refer to this document for consistent variable names and symbols in code,
comments, and the report.
