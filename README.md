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
│   │   ├── causal_explainer.py   # XAI engine for causal analysis
│   │   └── evaluation.py         # Metrics and evaluation utilities
│   ├── data_adapters/            # Dataset loaders
│   │   └── reddit_loader.py      # Reddit dataset adapter
│   ├── data_generation/          # Synthetic data generation
│   │   ├── dataset_generation.py # Dataset creation utilities
│   │   ├── generate_graph.py     # SBM graph generator
│   │   ├── generate_newcomer.py  # Newcomer simulation
│   │   └── perturbation.py       # Modularity perturbation analysis
│   ├── models/                   # Machine learning models
│   │   ├── gnn_model.py          # GraphSAGE architecture
│   │   ├── gnn_trainer.py        # Training loop & NeighborLoader
│   │   └── prediction_algorithms.py  # Heuristic baselines
│   ├── plotting/                 # Visualization
│   │   └── generate_paper_plots_and_diagrams.py
│   └── utils/                    # Utilities
│       └── cleanup.py            # Resource management
├── data/                         # Generated/downloaded datasets
│   ├── sbm_baseline/             # Synthetic SBM graphs
│   ├── org_onboarding/           # Organizational simulation data
│   └── Reddit/                   # Reddit community dataset
├── results/                      # Experiment outputs (CSVs, reports)
├── figures/                      # Generated plots and diagrams
├── paper/                        # LaTeX paper source
├── docs/                         # Documentation
│   ├── context.md                # Project context and architecture
│   ├── notation.md               # Mathematical notation reference
│   └── references.md             # Related literature
└── requirements.txt              # Python dependencies
```

---

## 🔬 Methodology

### Information Regimes

| Regime | Description     | Information Available                |
| ------ | --------------- | ------------------------------------ |
| **R0** | Prior only      | No information                       |
| **R1** | Attributes only | Node features                        |
| **R2** | Edges only      | First $m$ observed connections       |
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

$$R_{S/A} = \frac{ACE_{struct}}{ACE_{attr} + \epsilon}$$

---

## Usage

### Running Experiments

```bash
cd src

# Run on synthetic SBM baseline dataset
python experiment_main.py --dataset sbm_baseline --trials 120

# Run on organizational onboarding simulation
python experiment_main.py --dataset org_onboarding --trials 120

# Run on real-world Reddit dataset
python experiment_main.py --dataset reddit --trials 120
```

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
| `causal_analysis_results_*.csv` | Causal metrics per $m$ value      |
| `perturbation_modularity.csv`   | Modularity change statistics      |
| `experiment_findings_*.md`      | Auto-generated research report    |

### Figures (`figures/`)

| File                               | Description                      |
| ---------------------------------- | -------------------------------- |
| `prediction_accuracy_*.png`        | Accuracy vs. observed edges      |
| `causal_crossover_*.png`           | Attribute → Structure transition |
| `causal_reasoner_mechanisms_*.png` | Homophily vs. Triadic Closure    |
| `project_causal_workflow.png`      | XAI pipeline diagram             |
| `perturbation_*.png`               | Modularity perturbation plots    |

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
- **Batched Inference**: Vectorized perturbation analysis for efficiency
- **Scalable Training**: NeighborLoader for large-scale graphs (Reddit: 230k
  nodes)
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
