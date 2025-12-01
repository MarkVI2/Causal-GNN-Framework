# Newcomer Onboarding as Network Perturbation

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.0+-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)

A research framework for studying the **"Cold-Start" problem** in social
networks using Graph Neural Networks (GNNs) and Explainable AI (XAI). This
project investigates how newcomers integrate into established communities and
quantifies the transition from attribute-based to structure-based predictions.

## Research Questions

1. **Prediction Accuracy**: How accurately can we predict which cluster a
   newcomer will belong to, given limited information (attributes and/or early
   edges)?
2. **Information Threshold**: How much information is needed for reliable
   prediction?
3. **Community Perturbation**: How does onboarding affect the community
   structure (modularity)?
4. **Causal Mechanisms**: What drives predictions—homophily or triadic closure?

---

## Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (optional, but recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/pilidium/soccomp.git
cd soccomp

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# (Optional) Install PyG extensions for GPU acceleration
pip install pyg-lib torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
```

---

## 📁 Project Structure

```
soccomp/
├── src/                          # Source code
│   ├── experiment_main.py        # 🎮 Main experiment orchestrator
│   ├── analysis/                 # Analysis and evaluation
│   │   ├── causal_explainer.py   # XAI: Average Causal Effect (ACE) engine
│   │   └── evaluation.py         # Accuracy metrics and result aggregation
│   ├── data_adapters/            # Dataset loaders
│   │   └── reddit_loader.py      # Reddit dataset adapter with subgraph sampling
│   ├── data_generation/          # Synthetic data generation
│   │   ├── dataset_generation.py # Batch dataset creation utilities
│   │   ├── generate_graph.py     # Stochastic Block Model (SBM) generator
│   │   ├── generate_newcomer.py  # Newcomer node simulation
│   │   └── perturbation.py       # Modularity perturbation analysis
│   ├── models/                   # Machine learning models
│   │   ├── gnn_model.py          # GraphSAGE architecture (inductive)
│   │   ├── gnn_trainer.py        # Training loop with NeighborLoader
│   │   └── prediction_algorithms.py  # Heuristic baselines (6 methods)
│   ├── plotting/                 # Visualization
│   │   └── generate_paper_plots_and_diagrams.py  # Figure generation
│   └── utils/                    # Utilities
│       └── cleanup.py            # Cache/artifact cleanup
├── data/                         # Generated/downloaded datasets
│   ├── sbm_baseline/             # Synthetic SBM graphs (25 instances)
│   │   ├── graph_*.edgelist      # Edge lists
│   │   ├── attributes_*.npy      # Node feature matrices
│   │   ├── cluster_labels_*.csv  # Ground-truth cluster assignments
│   │   └── metadata.json         # Dataset configuration
│   ├── org_onboarding/           # Organizational onboarding simulation
│   └── Reddit/                   # Reddit dataset (auto-downloaded via PyG)
├── results/                      # Experiment outputs (CSVs, reports)
├── figures/                      # Generated plots and diagrams
├── paper/                        # LaTeX paper source
│   └── soccomp.tex               # Main paper document
├── docs/                         # Documentation
│   ├── context.md                # Project context and architecture
│   ├── notation.md               # Mathematical notation reference
│   └── references.md             # Related literature and citations
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🔬 Methodology

### Information Regimes


| Regime | Description     | Information Available                |
| ------ | --------------- | ------------------------------------ |
| **R0** | Prior only      | No information                       |
| **R1** | Attributes only | Node features                        |
| **R2** | Edges only      | First$m$ observed connections        |
| **R3** | Hybrid          | Attributes + early edges             |
| **R4** | Graph Learning  | Full GNN with attributes + structure |

### Prediction Algorithms

- **Prior**: Assign to largest cluster
- **Centroid**: Nearest cluster centroid in attribute space
- **k-NN**: Majority vote among k nearest attribute neighbors
- **Neighbor Majority**: Majority vote among graph neighbors
- **Hybrid**: Combines centroid + neighbor signals
- **GraphSAGE**: Inductive GNN learning structure + attributes

### Causal Analysis Framework

The project implements a structural causal model approach:

- **Average Causal Effect (ACE)**: Measures prediction drop when edges are
  removed
- **Fidelity- ($Fid_-$)**: Model fragility metric under perturbation
- **Structure vs. Attribute Ratio ($R_{S/A}$)**: Determines prediction driver

$$
R_{S/A} = \frac{ACE_{struct}}{ACE_{attr} + \epsilon}
$$

---

## Usage

### Running Experiments

```bash
# Activate virtual environment first
source venv/bin/activate

# Run synthetic experiments (default, fast)
python src/experiment_main.py --trials 200

# Run on pre-generated SBM baseline dataset
python src/experiment_main.py --dataset sbm_baseline --trials 120

# Run on organizational onboarding simulation
python src/experiment_main.py --dataset org_onboarding --trials 120

# Run on real-world Reddit dataset (memory-intensive, auto-capped at 30 trials)
python src/experiment_main.py --dataset reddit --trials 30
```

**Note**: Reddit experiments are automatically capped at 30 trials maximum due to memory constraints, regardless of the `--trials` argument.

### Generating Datasets

```bash
cd src/data_generation
python dataset_generation.py
```

### Compiling the Paper

```bash
cd paper
pdflatex soccomp.tex
```

---

## Outputs

### Results (`results/`)


| File                            | Description                       |
| ------------------------------- | --------------------------------- |
| `prediction_accuracy_*.csv`     | Accuracy by method and edge count |
| `causal_analysis_results_*.csv` | Causal metrics per$m$ value       |
| `perturbation_modularity.csv`   | Modularity change statistics      |
| `experiment_findings_*.md`      | Auto-generated research report    |

### Figures (`figures/`)


| File                               | Description                       |
| ---------------------------------- | --------------------------------- |
| `prediction_accuracy_*.png`        | Accuracy vs. observed edges       |
| `causal_crossover_*.png`           | Attribute → Structure transition |
| `causal_reasoner_mechanisms_*.png` | Homophily vs. Triadic Closure     |
| `project_causal_workflow.png`      | XAI pipeline diagram              |
| `perturbation_*.png`               | Modularity perturbation plots     |

---

## Key Findings

1. **Fragility at Low $m$**: At $m=3$ edges, high Fidelity- (~0.30) indicates
   the model is fragile—removing a single edge destroys the prediction.
2. **Resilience at High $m$**: At $m=10$ edges, Fidelity- drops to <0.05,
   showing robust topology-based predictions.
3. **Accuracy Recovery**: Prediction accuracy recovers from ~66% to >90% as edge
   count increases, validating the GraphSAGE model's ability to leverage
   structure.

---

## Technical Features

- **Device Agnostic**: Auto-detects CUDA, MPS (Apple Silicon), or CPU
- **Memory-Optimized**:
  - Subgraph sampling (200 node limit for Reddit)
  - Chunked causal analysis (4-neighbor batches)
  - Edge masking instead of graph cloning
  - Aggressive garbage collection
- **Batched Inference**: Vectorized perturbation analysis for efficiency
- **Scalable Training**:
  - NeighborLoader for large graphs (Reddit: 230k nodes)
  - Batch size: 1024 (configurable)
  - Epochs: 10 for Reddit, 30 for synthetic
- **Inductive Learning**: GraphSAGE supports newcomer prediction without retraining
- **Modular Architecture**: Clean separation of concerns for extensibility

---

## Documentation

- **[Notation Reference](docs/notation.md)**: Mathematical symbols and
  conventions
- **[Project Context](docs/context.md)**: Architecture and implementation
  details
- **[References](docs/references.md)**: Related literature and citations

---

## Citation

```bibtex
@misc{soccomp2025,
  title={Newcomer Onboarding as Network Perturbation: A Causal Analysis Framework},
  author={Social Computing Research},
  year={2025},
  howpublished={\url{https://github.com/pilidium/soccomp}}
}
```

---

## License

This project is for academic research purposes.

## Cleanup

To remove build artifacts and caches:

```bash
python cleanup.py
```

---

For questions or contributions, see the LaTeX report or contact the authors.
