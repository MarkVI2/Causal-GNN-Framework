# Project Context: Causal Analysis of Cold-Start Social Onboarding

This document provides a comprehensive overview of the project's current state,
focusing on the causal inference framework, computational optimizations, and
experimental findings. It serves as a reference for AI agents working on this
codebase.

## 1. Project Objective

To simulate and analyze the **"Cold-Start" problem** in social networks
(inductive setting) using Graph Neural Networks (GNNs) and Explainable AI (XAI).
The goal is to quantify how a model transitions from relying on **Attributes**
to relying on **Graph Structure** (Topology) as a newcomer forms more
connections ($m$).

## 2. Causal Framework & Notation

The project utilizes a structural causal model approach to explain GNN
predictions.

### Core Concepts

- **Intervention ($do$-calculus):** We perform topological interventions by
  removing edges or perturbing attributes to observe the change in prediction
  confidence.
- **Average Causal Effect (ACE):**
  $$ACE_{do(e=0)} = P(y=k|G) - P(y=k|G_{do(e=0)})$$ The drop in probability for
  the predicted class $k$ when edge $e$ is removed.
- **Fidelity- ($Fid_-$):** A metric of faithfulness. It measures the drop in
  accuracy/confidence when the "most important" causal features are removed.
  High $Fid_-$ implies the model relies heavily on those features.
- **Structure vs. Attribute Ratio ($R_{S/A}$):**
  $$R_{S/A} = \frac{ACE_{struct}}{ACE_{attr} + \epsilon}$$ Determines if the
  prediction is driven by topology ($>1$) or node features ($<1$).

### Causal Mechanisms

1.  **Homophily:** Influence of a single connection to a "Hub" or influential
    neighbor.
2.  **Triadic Closure:** Synergy effect where removing a _pair_ of edges forming
    a triangle causes a greater drop than the sum of individual removals.

## 3. System Architecture & Implementation

### A. Orchestration (`experiment_main.py`)

- **Role:** Unified entry point for all experiments (Prediction, Perturbation,
  and Causal Analysis).
- **Workflow:**
  - **Synthetic Data:**
    1.  Generates SBM graphs on-the-fly or loads from file.
    2.  Trains `GraphSAGE` (Inductive).
    3.  Runs Prediction Experiment (Heuristics vs GNN).
    4.  Runs Perturbation Experiment (Modularity analysis).
    5.  Runs Causal Analysis (Hard Cold-Start simulation).
  - **Reddit Data (`--dataset reddit`):**
    1.  Loads Reddit dataset via `RedditAdapter` (handles download/integrity).
    2.  Trains `GraphSAGE` using `NeighborLoader` for scalability.
    3.  Runs Prediction Experiment (Heuristics vs GNN) on sampled subgraphs.
    4.  Runs Causal Analysis on the same subgraphs.
    5.  (Skips Perturbation due to scale).
- **CLI:** Supports `--dataset`, `--trials`, `--m_values` arguments.

### B. Data Adapters (`data_adapters/`)

- **`reddit_loader.py`:**
  - Manages the large-scale Reddit dataset (PyG `Reddit`).
  - Implements integrity checks for raw files.
  - Provides `sample_reddit_newcomer` to simulate cold-start scenarios by
    sampling a newcomer and their local subgraph (2-hop context).
  - Uses `NeighborLoader` for efficient mini-batch training.

### C. Causal Explainer (`causal_explainer.py`)

- **Role:** The XAI engine.
- **Key Methods:**
  - `explain_homophily`: Single-edge removal ACE.
  - `explain_triadic_closure`: Pairwise edge removal for triangles.
  - `compare_structure_vs_attributes`: Global structural vs. attribute
    perturbation.

### D. Reporting (`generate_paper_plots_and_diagrams.py`)

- **Role:** Analysis and Visualization.
- **Outputs:**
  - **Plots:** Causal Crossover (Line), Causal Mechanisms (Stacked Bar),
    Workflow Diagram.
  - **Report:** `results/experiment_findings.md` (Automated natural language
    interpretation of metrics).

## 4. Computational Optimizations

To ensure scalability and performance during the Monte Carlo simulations:

1.  **Device Agnostic:**

    - Auto-detects `cuda` (NVIDIA), `mps` (Apple Silicon/Metal), or `cpu`.
    - Tensors are explicitly moved to the correct device to prevent
      `RuntimeError: Expected all tensors to be on the same device`.

2.  **Batched Inference (Vectorization):**

    - Instead of iterating through perturbations one by one (which is slow),
      `CausalGraphExplainer` constructs a **single Batch** containing all
      perturbed versions of the graph.
    - Runs a **single forward pass** of the GNN to get predictions for all
      counterfactuals simultaneously.

3.  **Scalable Training (Reddit):**
    - Uses `NeighborLoader` (`gnn_trainer.py`) to train GraphSAGE on the large
      Reddit graph (230k nodes) without loading the full adjacency matrix into
      memory for every operation.
    - Requires `torch-sparse` and `torch-scatter` for efficient sampling.

## 5. Key Experimental Findings (Hard Cold-Start)

By masking newcomer attributes, we isolated the structural signal:

1.  **Fragility at Low $m$:**

    - At $m=3$, the model shows **High Fidelity-** (e.g., ~0.30).
    - **Interpretation:** The model is "fragile"; removing a single edge
      destroys the prediction because there is no attribute signal to fall back
      on.

2.  **Resilience at High $m$:**

    - At $m=10$, Fidelity- drops significantly (e.g., < 0.05).
    - **Interpretation:** The topology becomes robust. The model aggregates
      information from many neighbors, so no single edge is critical.

3.  **Accuracy Recovery:**
    - Accuracy starts low (~66%) but recovers to near perfect (>90%) as $m$
      increases, proving the GraphSAGE model successfully learns to use topology
      when attributes are unavailable.

## 6. Artifacts

- **Code:** `run_causal_experiment.py`, `causal_explainer.py`,
  `generate_paper_plots_and_diagrams.py`
- **Data:** `results/causal_analysis_results.csv`
- **Documentation:** `notation.md`, `references.md`,
  `results/experiment_findings.md`
- **Figures:** `figures/causal_crossover.png`,
  `figures/causal_reasoner_mechanisms.png`,
  `figures/project_causal_workflow.png`
