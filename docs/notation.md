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

## Causal Inference in Graphs

### Average Causal Effect (ACE)

The Average Causal Effect of an edge $e$ on the prediction $y$ for a target node
is defined as the difference in the probability of the predicted class $k$
between the original graph $G$ and the graph $G_{do(e=0)}$ where the edge $e$
has been removed (intervened upon).

$$ACE_{do(e=0)} = P(y=k|G) - P(y=k|G_{do(e=0)})$$

Where:

- $G$: The original graph structure and attributes.
- $G_{do(e=0)}$: The counterfactual graph where edge $e$ is forced to be absent
  (topological intervention).
- $P(y=k|\cdot)$: The probability assigned by the model to the originally
  predicted class $k$.

### Fidelity (Faithfulness)

Fidelity measures how faithful the explanation (identified important edges) is
to the model's true behavior.

- **Fidelity- ($Fid_-$)**: The drop in prediction probability when the "most
  important" causal features (edges with high ACE) are removed.
  $$Fid_- = P(y=k|G) - P(y=k|G_{do(E_{important}=\emptyset)})$$ High $Fid_-$
  implies the model relies heavily on those features (Structural Fragility).

- **Fidelity+ ($Fid_+$)**: The prediction probability when _only_ the important
  features are kept.

### Structure vs. Attribute Dominance

To quantify the relative importance of topological structure versus node
attributes for a specific prediction, we define the **Structure vs. Attribute
Ratio**:

$$R_{S/A} = \frac{ACE_{struct}}{ACE_{attr} + \epsilon}$$

Where:

- $ACE_{struct} = P(y=k|G) - P(y=k|G_{do(E_{target}=\emptyset)})$: The causal
  effect of removing _all_ edges connected to the target node (Zero-Shot
  topology).
- $ACE_{attr} = P(y=k|G) - P(y=k|G_{do(X_{target}=\bar{X})})$: The causal effect
  of replacing the target node's attributes with the global mean feature vector
  $\bar{X}$.
- $\epsilon$: A small constant for numerical stability.

If $R_{S/A} > 1$, the prediction is **Structure-Dominant**. If $R_{S/A} < 1$,
the prediction is **Attribute-Dominant**.

## Misc

- $d$: Attribute vector dimension
- $p_{\text{in}}$: Intra-cluster edge probability
- $p_{\text{out}}$: Inter-cluster edge probability

---

Refer to this document for consistent variable names and symbols in code,
comments, and the report.
