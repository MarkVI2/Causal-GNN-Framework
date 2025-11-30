# Newcomer Onboarding as Network Perturbation

This project simulates a social network with well-defined clusters and studies
how a **newcomer (outsider)** joins:

1. How accurately can we predict which cluster the newcomer will belong to,
   given limited information (attributes and/or early edges)?
2. How much information is needed for reliable prediction?
3. How does onboarding perturb the community structure (modularity)?

---

## Setup

From inside the `soccomp` directory:

```bash
# Create and activate virtual environment (example name: soccomp)
python -m venv soccomp
source soccomp/bin/activate        # Linux/macOS
# On Windows: soccomp\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Project Structure

- `generate_graph.py`, `generate_newcomer.py`, `perturbation.py`,
  `prediction_algorithms.py`, `evaluation.py`: Core experiment modules
- `gnn_model.py`, `gnn_trainer.py`: Graph Neural Network (GraphSAGE)
  implementation and training
- `dataset_generation.py`: Generates and saves datasets
- `experiment_main.py`: Runs prediction and perturbation experiments
- `data/`: Generated graphs and metadata
- `results/`, `figures/`: Experiment outputs
- `notation.md`: Standardized notation
- `references.md`: Key related works
- `soccomp.tex`: LaTeX report

---

## Usage

1. (Optional) Create a virtual environment and install requirements:

   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   pip install pyg-lib -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
   ```

2. Generate datasets:

   ```bash
   python dataset_generation.py
   ```

3. Run experiments:

   ```bash
   python experiment_main.py --dataset sbm_baseline --trials 120
   python experiment_main.py --dataset org_onboarding --trials 120
   python experiment_main.py --dataset reddit --trials 120
   ```

4. Compile the report:

   ```bash
   pdflatex soccomp.tex
   ```

---

**Outputs:**

- `results/experiment_findings.md`: Automated research report.
- `figures/causal_crossover.png`: Plot showing the transition from Attribute to
  Structure dominance.
- `figures/causal_reasoner_mechanisms.png`: Stacked bar chart of Homophily vs.
  Triadic Closure.
- `figures/project_causal_workflow.png`: Diagram of the XAI pipeline.

---

## Notation

See `notation.md` for all symbols and conventions.

---

## References

See `references.md` for related literature.

---

## Cleanup

To remove build artifacts and caches:

```bash
python cleanup.py
```

---

For questions or contributions, see the LaTeX report or contact the authors.
