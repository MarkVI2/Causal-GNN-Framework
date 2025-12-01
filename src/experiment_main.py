"""Experiment runner for prediction, perturbation, and causal analyses.

This module orchestrates four experiment families:

1. **Prediction Experiments**:
   - `run_prediction_experiment()`: Synthetic graphs with varying observed edges (m).
   - `run_prediction_experiment_on_dataset()`: Pre-generated dataset files.
   - `run_reddit_prediction_experiment()`: Real-world Reddit data with causal analysis.
   
   Evaluates 6 newcomer cluster assignment strategies:
   - Prior (largest cluster)
   - Attribute centroid similarity (cosine)
   - k-NN in attribute space
   - Neighbor majority vote
   - Hybrid (attribute + neighbor)
   - GNN (GraphSAGE inductive)

2. **Perturbation Experiment** (`run_perturbation_experiment`):
   Measures graph modularity change after newcomer onboarding.

3. **Causal Analysis** (`run_causal_analysis`):
   Uses Average Causal Effect (ACE) to explain GNN predictions:
   - Homophily analysis (edge-wise importance)
   - Structure vs Attributes comparison
   - Fidelity metrics (model faithfulness)

4. **Helper Functions**:
   - `train_model()`: Generic GNN training loop
   - `prepare_data_object()`: NetworkX to PyG Data conversion
   - `add_newcomer_to_data()`: Inductive newcomer integration
   - `load_graph_from_dataset()`: File-based graph loading

**Artifacts Saved**:
  - `results/`: CSV files with accuracies, causal scores, modularity stats
  - `figures/`: PNG plots (accuracy curves, causal heatmaps, perturbation histograms)

**Usage**:
  ```bash
  # Synthetic experiments (default)
  python src/experiment_main.py --trials 200
  
  # Reddit experiment with causal analysis
  python src/experiment_main.py --dataset reddit --trials 30
  
  # Pre-generated dataset
  python src/experiment_main.py --dataset org_onboarding --trials 100
  ```

**Memory Optimization**:
  Reddit experiments use:
  - Subgraph limit: 200 nodes
  - Batch size: 1024
  - Chunked causal analysis (max 15 neighbors, chunk size 4)
  - GPU/MPS acceleration when available

All functions return in-memory results (dicts/DataFrames) for further analysis.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_generation.generate_graph import generate_clustered_graph
from data_generation.dataset_generation import load_dataset
from data_generation.generate_newcomer import generate_newcomer
from models.prediction_algorithms import (
    predict_prior,
    predict_attribute_centroid,
    predict_knn_attribute,
    predict_neighbor_majority,
    predict_hybrid,
    predict_gnn,
)
from models.gnn_trainer import train_gnn, train_reddit_model
from analysis.evaluation import evaluate, results_to_dataframe
from data_generation.perturbation import onboarding_modularity_change
from data_adapters.reddit_loader import RedditAdapter
from models.gnn_model import GraphSAGE
import torch
from tqdm import tqdm
from torch_geometric.utils import from_networkx
from torch_geometric.data import Data
from analysis.causal_explainer import CausalGraphExplainer
from plotting.generate_paper_plots_and_diagrams import generate_all_artifacts
import torch.nn.functional as F
import networkx as nx

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


def run_prediction_experiment(
    num_trials: int = 200,
    m_values=None,
    k_knn: int = 5,
    noise_level: float = 0.6,  # Increased from default 0.1 to make task harder
):
    """Run newcomer cluster prediction experiments.

    For each value of ``m`` (the number of newcomer edges observed), the
    experiment simulates ``num_trials`` independent graphs plus newcomer
    generations and records accuracy for multiple prediction algorithms.

    Args:
        num_trials (int): Number of Monte Carlo trials per ``m`` value.
        m_values (Sequence[int] | None): List of observed-edge counts to
            evaluate. Defaults to ``[0, 1, 3, 5, 10]`` if ``None``.
        k_knn (int): Number of neighbors for the k-NN attribute-based
            prediction method.
        noise_level (float): Standard deviation of attribute noise.
    """
    if m_values is None:
        m_values = [0, 1, 3, 5, 10]

    # We'll collect accuracies per (method, m)
    # methods: 'prior', 'attr_centroid', 'knn_attr', 'neighbors', 'hybrid', 'gnn'
    results = {
        "prior": {},
        "attr_centroid": {},
        "knn_attr": {},
        "neighbors": {},
        "hybrid": {},
        "gnn": {},
    }

    for m in m_values:
        preds_prior = []
        preds_attr = []
        preds_knn = []
        preds_neighbors = []
        preds_hybrid = []
        preds_gnn = []
        trues = []

        for _ in range(num_trials):
            # 1) Generate graph
            G, cluster_labels, attributes, centroids = generate_clustered_graph(noise=noise_level)

            # Train GNN (Inductive setup: train on G, predict on newcomer)
            num_classes = len(centroids)
            # Only print training progress for the first trial to avoid spam
            is_first_trial = (len(trues) == 0)
            gnn_model = train_gnn(G, attributes, cluster_labels, num_classes, epochs=30, verbose=is_first_trial)

            # 2) Cluster sizes for prior baseline
            cluster_sizes = {}
            for c in cluster_labels.values():
                cluster_sizes[c] = cluster_sizes.get(c, 0) + 1

            # 3) Generate newcomer
            attr, edges, true_c = generate_newcomer(
                G,
                centroids,
                cluster_labels,
                num_edges=10,  # final edges
                attr_noise=noise_level,
            )
            observed_edges = edges[:m]  # edges we "see" in this regime

            # 4) Predictions
            # prior baseline (doesn't depend on m or attr/edges)
            probs_prior = predict_prior(cluster_sizes)
            preds_prior.append(np.argmax(probs_prior))

            # attribute-based centroid
            probs_attr = predict_attribute_centroid(attr, centroids)
            preds_attr.append(np.argmax(probs_attr))

            # k-NN attribute
            probs_knn = predict_knn_attribute(
                attr, attributes, cluster_labels, k=k_knn
            )
            preds_knn.append(np.argmax(probs_knn))

            # neighbor-majority (edge-only style)
            probs_neighbors = predict_neighbor_majority(
                observed_edges, cluster_labels, num_clusters=num_classes
            )
            preds_neighbors.append(np.argmax(probs_neighbors))

            # hybrid
            probs_hybrid = predict_hybrid(
                attr, centroids, observed_edges, cluster_labels
            )
            preds_hybrid.append(np.argmax(probs_hybrid))

            # GNN
            newcomer_id = len(G.nodes)
            affinity_vector = predict_gnn(
                gnn_model, G, attributes, newcomer_id, attr, observed_edges
            )
            # Ensure the newcomer is added to the graph
            G.add_node(newcomer_id, attributes=attr)
            G.add_edges_from(edges)
            
            # Check for index out-of-bounds issues
            if newcomer_id >= len(G.nodes):
                raise IndexError(f"Newcomer ID {newcomer_id} is out of bounds for the graph with {len(G.nodes)} nodes.")
            
            preds_gnn.append(np.argmax(affinity_vector))

            trues.append(true_c)

        # 5) Compute accuracies for this m
        results["prior"][m] = evaluate(preds_prior, trues)
        results["attr_centroid"][m] = evaluate(preds_attr, trues)
        results["knn_attr"][m] = evaluate(preds_knn, trues)
        results["neighbors"][m] = evaluate(preds_neighbors, trues)
        results["hybrid"][m] = evaluate(preds_hybrid, trues)
        results["gnn"][m] = evaluate(preds_gnn, trues)

        print(
            f"[m={m}] prior={results['prior'][m]:.3f}, "
            f"attr_centroid={results['attr_centroid'][m]:.3f}, "
            f"knn_attr={results['knn_attr'][m]:.3f}, "
            f"neighbors={results['neighbors'][m]:.3f}, "
            f"hybrid={results['hybrid'][m]:.3f}, "
            f"gnn={results['gnn'][m]:.3f}"
        )



    # Convert to DataFrame and save
    df = results_to_dataframe(results)
    csv_path = RESULTS_DIR / "prediction_accuracy.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved prediction results to {csv_path}")

    # Plot accuracy vs m for each method
    fig, ax = plt.subplots()

    for method in results.keys():
        ms = sorted(results[method].keys())
        accs = [results[method][mm] for mm in ms]
        ax.plot(ms, accs, marker="o", label=method)

    ax.set_xlabel("Number of Observed Edges (m)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Prediction Accuracy vs Observed Edges")
    ax.legend()
    ax.grid(True)

    fig_path = FIGURES_DIR / "prediction_accuracy.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)

    print(f"Saved prediction accuracy plot to {fig_path}")

    return results


def run_prediction_experiment_on_dataset(
    dataset_path: Path,
    m_values=None,
    k_knn: int = 5,
    num_trials: int = 200,
    results_prefix: str = "dataset",
):
    """Run prediction algorithms using pre-generated graphs in a dataset.

    Graphs are loaded once; trials sample graphs with replacement to reach
    the desired number of trials per m.
    """
    if m_values is None:
        m_values = [0, 1, 3, 5, 10]

    graphs = load_dataset(dataset_path)
    if not graphs:
        raise ValueError(f"No graphs found in {dataset_path}")

    results = {
        "prior": {},
        "attr_centroid": {},
        "knn_attr": {},
        "neighbors": {},
        "hybrid": {},
        "gnn": {},
    }

    for m in m_values:
        preds = {k: [] for k in results.keys()}
        trues = []

        for t in range(num_trials):
            G, cluster_labels, attributes, centroids = graphs[t % len(graphs)]

            # Train GNN (Inductive setup)
            num_classes = len(centroids)
            # Only print training progress for the first trial of the first m to avoid spam
            is_first_trial = (t == 0 and m == m_values[0])
            gnn_model = train_gnn(G, attributes, cluster_labels, num_classes, epochs=30, verbose=is_first_trial)

            # Cluster sizes for prior baseline
            cluster_sizes = {}
            for c in cluster_labels.values():
                cluster_sizes[c] = cluster_sizes.get(c, 0) + 1

            # Generate newcomer (attributes + edges) relative to existing graph
            attr, edges, true_c = generate_newcomer(
                G, centroids, cluster_labels, num_edges=10
            )
            observed_edges = edges[:m]

            preds["prior"].append(np.argmax(predict_prior(cluster_sizes)))
            preds["attr_centroid"].append(np.argmax(predict_attribute_centroid(attr, centroids)))
            preds["knn_attr"].append(
                np.argmax(predict_knn_attribute(attr, attributes, cluster_labels, k=k_knn))
            )
            preds["neighbors"].append(
                np.argmax(predict_neighbor_majority(observed_edges, cluster_labels, num_clusters=num_classes))
            )
            preds["hybrid"].append(
                np.argmax(predict_hybrid(attr, centroids, observed_edges, cluster_labels))
            )
            
            # GNN Prediction
            newcomer_id = len(G.nodes)
            affinity_vector = predict_gnn(
                gnn_model, G, attributes, newcomer_id, attr, observed_edges
            )
            # Ensure the newcomer is added to the graph
            G.add_node(newcomer_id, attributes=attr)
            # edges is a list of neighbor node IDs, convert to edge tuples
            edge_tuples = [(newcomer_id, neighbor) for neighbor in edges]
            G.add_edges_from(edge_tuples)
            
            # Check for index out-of-bounds issues
            if newcomer_id >= len(G.nodes):
                raise IndexError(f"Newcomer ID {newcomer_id} is out of bounds for the graph with {len(G.nodes)} nodes.")
            
            preds["gnn"].append(np.argmax(affinity_vector))

            trues.append(true_c)

        for method in results.keys():
            results[method][m] = evaluate(preds[method], trues)

        print(
            f"[DATASET m={m}] prior={results['prior'][m]:.3f}, "
            f"attr_centroid={results['attr_centroid'][m]:.3f}, "
            f"knn_attr={results['knn_attr'][m]:.3f}, "
            f"neighbors={results['neighbors'][m]:.3f}, "
            f"hybrid={results['hybrid'][m]:.3f}, "
            f"gnn={results['gnn'][m]:.3f}"
        )

    df = results_to_dataframe(results)
    csv_path = RESULTS_DIR / f"prediction_accuracy_{results_prefix}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset prediction results to {csv_path}")

    fig, ax = plt.subplots()
    for method in results.keys():
        ms = sorted(results[method].keys())
        accs = [results[method][mm] for mm in ms]
        ax.plot(ms, accs, marker="o", label=method)
    ax.set_xlabel("Number of Observed Edges (m)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Prediction Accuracy vs m ({results_prefix})")
    ax.legend(); ax.grid(True)
    fig_path = FIGURES_DIR / f"prediction_accuracy_{results_prefix}.png"
    plt.tight_layout(); plt.savefig(fig_path, dpi=300); plt.close(fig)
    print(f"Saved dataset prediction accuracy plot to {fig_path}")
    return results


def run_perturbation_experiment(num_trials: int = 200, dataset_name: str = "synthetic"):
    """Study modularity changes induced by onboarding a newcomer.

    Each trial generates a clustered graph, samples a newcomer with a set
    of edges, then computes modularity before and after adding the
    newcomer, along with descriptive statistics about cross-cluster edges.

    Args:
        num_trials (int): Number of Monte Carlo trials to run.
        dataset_name (str): Name of the dataset for file naming.

    Returns:
        pandas.DataFrame: One row per trial with columns:
            ``['trial', 'true_cluster', 'num_edges', 'num_cross_edges',
            'modularity_before', 'modularity_after', 'delta_modularity']``.
    """
    records = []

    for t in range(num_trials):
        G, cluster_labels, attributes, centroids = generate_clustered_graph()
        attr, edges, true_c = generate_newcomer(
            G,
            centroids,
            cluster_labels,
            num_edges=10,
        )

        # Count cross-cluster edges for this newcomer
        num_edges_total = len(edges)
        num_cross = 0
        for n in edges:
            if cluster_labels[n] != true_c:
                num_cross += 1

        q_before, q_after, delta_q = onboarding_modularity_change(
            G, cluster_labels, newcomer_cluster=true_c, neighbors=edges
        )

        records.append(
            {
                "trial": t,
                "true_cluster": true_c,
                "num_edges": num_edges_total,
                "num_cross_edges": num_cross,
                "modularity_before": q_before,
                "modularity_after": q_after,
                "delta_modularity": delta_q,
            }
        )

        if (t + 1) % 20 == 0:
            print(
                f"[Perturbation] completed {t+1}/{num_trials} trials "
                f"(last delta_q={delta_q:.4f})"
            )

    df = pd.DataFrame(records)
    safe_name = dataset_name.replace(" ", "_").replace("/", "_")
    csv_path = RESULTS_DIR / f"perturbation_modularity_{safe_name}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved perturbation results to {csv_path}")

    # Simple plot: histogram of delta modularity
    fig, ax = plt.subplots()
    ax.hist(df["delta_modularity"], bins=20)
    ax.set_xlabel("Delta Modularity (Q_after - Q_before)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Distribution of Modularity Change ({dataset_name})")
    fig_path = FIGURES_DIR / f"perturbation_delta_modularity_hist_{safe_name}.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"Saved perturbation histogram to {fig_path}")

    # Optional: scatter of num_cross_edges vs delta_modularity
    fig, ax = plt.subplots()
    ax.scatter(df["num_cross_edges"], df["delta_modularity"])
    ax.set_xlabel("Number of Cross-Cluster Edges")
    ax.set_ylabel("Delta Modularity")
    ax.set_title(f"Cross-Cluster Edges vs Modularity Change ({dataset_name})")
    fig_path = FIGURES_DIR / f"perturbation_cross_vs_delta_{safe_name}.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"Saved perturbation scatter plot to {fig_path}")

    return df


def run_reddit_prediction_experiment(num_trials=30, m_values=[3, 5, 10]):
    """Runs the prediction experiment on Reddit data WITH causal analysis.
    
    Memory-optimized version that:
    - Uses get_local_context_lite() (no NetworkX)
    - Limits subgraph sizes to 200 nodes
    - Processes causal analysis in small chunks
    - Aggressively cleans up memory after each trial
    
    Args:
        num_trials: Number of trials per m value. Default 30 for memory safety.
        m_values: List of edge counts to test.
    """
    import gc
    
    print("Initializing Reddit Adapter...")
    adapter = RedditAdapter()
    
    # Use smaller batch size for memory efficiency
    train_loader = adapter.get_train_loader(batch_size=256, num_neighbors=[10, 5])
    num_batches = getattr(adapter, 'num_train_batches', None)
    
    # Train Model
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    in_channels = adapter.dataset.num_features
    hidden_channels = 32  # Reduced for memory
    out_channels = adapter.dataset.num_classes
    
    print(f"\nModel config: in={in_channels}, hidden={hidden_channels}, out={out_channels}")
    print(f"Device: {DEVICE}")
    
    model = GraphSAGE(in_channels, hidden_channels, out_channels).to(DEVICE)
    model = train_reddit_model(model, train_loader, epochs=10, num_batches=num_batches)
    model.eval()
    
    # Free training loader memory
    del train_loader
    gc.collect()
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    
    # Compute Global Stats
    print("Computing global stats...")
    y = adapter.data.y.numpy()
    x = adapter.data.x.numpy()
    cluster_sizes = {}
    centroids = []
    unique_classes = sorted(list(set(y)))
    for c in unique_classes:
        mask = (y == c)
        cluster_sizes[c] = np.sum(mask)
        centroids.append(np.mean(x[mask], axis=0))
    centroids = np.array(centroids)
    
    results = {
        "prior": {},
        "attr_centroid": {},
        "knn_attr": {},
        "neighbors": {},
        "hybrid": {},
        "gnn": {},
    }
    
    for m in m_values:
        print(f"\nEvaluating for m={m} edges...")
        preds = {k: [] for k in results.keys()}
        trues = []
        causal_results = []  # Store causal analysis results
        
        for trial in tqdm(range(num_trials)):
            try:
                newcomer_idx, attr, sampled_edges, true_label, _ = adapter.sample_reddit_newcomer(m_edges=m, split='test')
                
                # Use LITE version - avoids NetworkX, much more memory efficient
                data_sub, newcomer_sub_idx, neighbors_sub = adapter.get_local_context_lite(
                    newcomer_idx, sampled_edges, hops=2, max_nodes=200  # Strict limit
                )
                
                # Move to device
                data_sub = data_sub.to(DEVICE)
                
                # Heuristics (simplified for lite version)
                preds["prior"].append(np.argmax(predict_prior(cluster_sizes)))
                preds["attr_centroid"].append(np.argmax(predict_attribute_centroid(attr, centroids)))
                
                # k-NN on subgraph attributes (excluding newcomer)
                x_sub_np = data_sub.x.cpu().numpy()
                y_sub_np = data_sub.y.cpu().numpy()
                attributes_for_knn = {i: x_sub_np[i] for i in range(data_sub.num_nodes) if i != newcomer_sub_idx}
                labels_for_knn = {i: y_sub_np[i] for i in range(data_sub.num_nodes) if i != newcomer_sub_idx}
                preds["knn_attr"].append(np.argmax(predict_knn_attribute(attr, attributes_for_knn, labels_for_knn, k=5, num_clusters=out_channels)))
                
                # Neighbor majority using the lite neighbors list
                labels_sub_dict = {i: y_sub_np[i] for i in range(data_sub.num_nodes)}
                probs_neighbor = predict_neighbor_majority(neighbors_sub, labels_sub_dict, num_clusters=out_channels)
                preds["neighbors"].append(np.argmax(probs_neighbor))
                
                probs_attr = predict_attribute_centroid(attr, centroids)
                probs_hybrid = (probs_attr + probs_neighbor) / 2
                preds["hybrid"].append(np.argmax(probs_hybrid))
                
                # GNN prediction (data_sub already has x, edge_index, y)
                with torch.no_grad():
                    out = model(data_sub.x, data_sub.edge_index)
                    pred_gnn = out[newcomer_sub_idx].argmax().item()
                preds["gnn"].append(pred_gnn)
                
                # Causal Analysis - ALWAYS RUN (core of experiment)
                explainer = CausalGraphExplainer(model, device=DEVICE)
                
                # Homophily analysis with memory-efficient settings
                homophily_res = explainer.explain_homophily(
                    data_sub, newcomer_sub_idx, 
                    max_neighbors=15,  # Limit neighbors analyzed
                    chunk_size=4       # Small chunks for memory
                )
                
                # Structure vs Attribute
                struct_res = explainer.compare_structure_vs_attributes(data_sub, newcomer_sub_idx)
                
                # Calculate Fidelity- (max ACE = max drop when removing most important edge)
                ace_scores = homophily_res.get('ace_scores', {})
                fidelity_minus = max(ace_scores.values()) if ace_scores else 0.0
                
                # Store results
                causal_results.append({
                    'm': m,
                    'trial': trial,
                    'true_label': true_label,
                    'pred_class': homophily_res.get('predicted_class'),
                    'confidence': homophily_res.get('original_confidence'),
                    'fidelity_minus': fidelity_minus,  # Key metric: model fragility
                    'driven_by_homophily': homophily_res.get('driven_by_homophily'),
                    'ace_structure': struct_res.get('ace_structure'),
                    'ace_attributes': struct_res.get('ace_attributes'),
                    'dominant_signal': struct_res.get('dominant_signal')
                })
                
                del explainer, homophily_res, struct_res
                
                # Memory cleanup after each trial
                del data_sub, out
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()
                gc.collect()
                
                trues.append(true_label)
                
            except Exception as e:
                print(f"Trial {trial} failed: {e}")
                gc.collect()  # Clean up even on failure
                continue
                
        for method in results.keys():
            if preds[method] and trues:
                results[method][m] = evaluate(preds[method], trues)
            else:
                results[method][m] = 0.0
            
        print(f"[Reddit m={m}] GNN Acc: {results['gnn'].get(m, 0):.3f}, Trials completed: {len(trues)}")
        
    # Save Prediction Results
    df = results_to_dataframe(results)
    csv_path = RESULTS_DIR / "prediction_accuracy_reddit.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved prediction results to {csv_path}")
    
    # Save Causal Analysis Results
    if causal_results:
        causal_df = pd.DataFrame(causal_results)
        causal_csv_path = RESULTS_DIR / "causal_analysis_reddit.csv"
        causal_df.to_csv(causal_csv_path, index=False)
        print(f"Saved causal analysis results to {causal_csv_path}")
        
        # Print summary
        print("\n=== Causal Analysis Summary ===")
        for m_val in m_values:
            m_data = causal_df[causal_df['m'] == m_val]
            if len(m_data) > 0:
                avg_fidelity = m_data['fidelity_minus'].mean()
                struct_dom = (m_data['dominant_signal'] == 'Structure').mean() * 100
                attr_dom = (m_data['dominant_signal'] == 'Attributes').mean() * 100
                homophily_rate = m_data['driven_by_homophily'].mean() * 100
                print(f"  m={m_val}: Fidelity-={avg_fidelity:.3f}, Structure-dominant: {struct_dom:.1f}%, Attr-dominant: {attr_dom:.1f}%, Homophily: {homophily_rate:.1f}%")
    
    # Plot
    fig, ax = plt.subplots()
    for method in results.keys():
        ms = sorted(results[method].keys())
        accs = [results[method][mm] for mm in ms]
        ax.plot(ms, accs, marker="o", label=method)
    ax.set_xlabel("Number of Observed Edges (m)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reddit Prediction Accuracy")
    ax.legend(); ax.grid(True)
    plt.savefig(FIGURES_DIR / "prediction_accuracy_reddit.png", dpi=300)
    plt.close()
    
    return results, causal_results


def run_causal_analysis(num_trials=50, dataset_path=None, dataset_type='synthetic'):
    setup_environment()
    
    results = []
    
    print(f"Running Causal Experiment with {num_trials} trials...")
    
    # Reddit Setup
    if dataset_type == 'reddit':
        # Note: For Reddit, we already ran causal analysis inside run_reddit_prediction_experiment
        # But if this function is called separately, we need to re-initialize.
        # However, the current architecture calls this separately in the main block.
        # Let's implement it here properly.
        print("Initializing Reddit Adapter...")
        adapter = RedditAdapter()
        train_loader = adapter.get_train_loader(batch_size=1024)
        
        # Train Model Once
        in_channels = adapter.dataset.num_features
        hidden_channels = 64
        out_channels = adapter.dataset.num_classes
        
        model = GraphSAGE(in_channels, hidden_channels, out_channels).to(DEVICE)
        model = train_reddit_model(model, train_loader, epochs=5)
        model.eval()
    elif dataset_path:
        print(f"Loading data from: {dataset_path}")
    
    for trial in range(num_trials):
        try:
            m_edges = np.random.randint(3, 11)
            
            if dataset_type == 'reddit':
                # Reddit Logic
                newcomer_idx, attr, sampled_edges, true_cluster, _ = adapter.sample_reddit_newcomer(m_edges=m_edges, split='test')
                
                # Get Local Context
                G_sub, newcomer_sub_idx, sub_to_orig, attributes_sub, labels_sub = adapter.get_local_context(
                    newcomer_idx, sampled_edges, hops=2
                )
                
                # Convert to PyG Data
                data_sub = from_networkx(G_sub)
                num_nodes_sub = G_sub.number_of_nodes()
                x_list = [attributes_sub[i] for i in range(num_nodes_sub)]
                y_list = [labels_sub[i] for i in range(num_nodes_sub)]
                
                data_sub.x = torch.tensor(np.array(x_list), dtype=torch.float)
                data_sub.y = torch.tensor(y_list, dtype=torch.long)
                data_with_newcomer = data_sub.to(DEVICE)
                newcomer_idx = newcomer_sub_idx # Update idx to be relative to subgraph
                
                # Model is already trained and ready
                
            else:
                # Synthetic/File Logic
                # 1. Generate Base Graph
                if dataset_path:
                    G, cluster_labels, attributes, centroids = load_graph_from_dataset(dataset_path, trial)
                else:
                    G, cluster_labels, attributes, centroids = generate_clustered_graph(num_clusters=3, sizes=[50]*3)
                
                data, node_to_idx = prepare_data_object(G, attributes, cluster_labels)
                
                # 2. Initialize and Train Model
                in_channels = data.x.shape[1]
                hidden_channels = 32
                out_channels = len(set(cluster_labels.values()))
                
                model = GraphSAGE(in_channels, hidden_channels, out_channels).to(DEVICE)
                model = train_model(model, data, epochs=50)
                
                # 3. Generate Newcomer
                newcomer_attr, newcomer_edges, true_cluster = generate_newcomer(
                    G, centroids, cluster_labels, num_edges=m_edges
                )
                
                # 4. Prepare Data with Newcomer
                data_with_newcomer, newcomer_idx = add_newcomer_to_data(data, newcomer_attr, newcomer_edges, node_to_idx)
                data_with_newcomer = data_with_newcomer.to(DEVICE)
                
                # --- HARD COLD-START SIMULATION ---
                # Mask newcomer attributes with noise to force topological reasoning
                data_with_newcomer.x[newcomer_idx] = torch.randn_like(data_with_newcomer.x[newcomer_idx])
            
            # 5. Causal Explanation
            explainer = CausalGraphExplainer(model, device=DEVICE)
            
            # A. Homophily Analysis
            homophily_res = explainer.explain_homophily(data_with_newcomer, newcomer_idx)
            # We can aggregate ACE scores. Let's take the max ACE (most influential edge)
            max_ace_homophily = 0.0
            if homophily_res['ace_scores']:
                max_ace_homophily = max(homophily_res['ace_scores'].values())
                
            # B. Triadic Closure Analysis
            triadic_res = explainer.explain_triadic_closure(data_with_newcomer, newcomer_idx)
            # Max synergy or max ACE both
            max_ace_triadic = 0.0
            if triadic_res['triangle_details']:
                max_ace_triadic = max([t['ace_both'] for t in triadic_res['triangle_details']])
                
            # C. Structure vs Attribute
            struct_res = explainer.compare_structure_vs_attributes(data_with_newcomer, newcomer_idx)
            
            # D. Prediction
            predicted_cluster = homophily_res.get('predicted_class', -1)
            
            results.append({
                'trial_id': trial,
                'm_edges': m_edges,
                'true_cluster': true_cluster,
                'predicted_cluster': predicted_cluster,
                'ace_homophily_max': max_ace_homophily,
                'ace_triadic_max': max_ace_triadic,
                'struct_influence_score': struct_res['ace_structure'],
                'attr_influence_score': struct_res['ace_attributes'],
                'struct_vs_attr_ratio': struct_res['ratio_struct_attr'],
                'dominant_signal': struct_res['dominant_signal']
            })
            
            if trial % 10 == 0:
                print(f"Trial {trial}/{num_trials} completed.")
                
        except RuntimeError as e:
            print(f"Trial {trial} failed: {e}")
            continue
            
    # Determine dataset name and output path
    if dataset_type == 'reddit':
        dataset_name = "Reddit"
    elif dataset_path:
        dataset_name = Path(dataset_path).name
    else:
        dataset_name = "Synthetic"
    
    safe_name = dataset_name.replace(" ", "_").replace("/", "_")
    output_filename = f"causal_analysis_results_{safe_name}.csv"
    output_path = RESULTS_DIR / output_filename

    # Save Results
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"\nExperiment Complete. Results saved to {output_path}")
    
    # Generate Plots and Report
    print(f"\nGenerating plots and report for dataset: {dataset_name}...")
    generate_all_artifacts(dataset_name=dataset_name)


def setup_environment():
    """Configures device and threading for optimization."""
    print(f"Using device: {DEVICE}")
    if DEVICE.type == 'cpu':
        torch.set_num_threads(torch.get_num_threads()) # Maximize CPU usage
    
    # Set seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)


def train_model(model, data, epochs=100, lr=0.01):
    """
    Trains the GraphSAGE model with sanity checks for divergence.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    data = data.to(DEVICE)
    
    best_loss = float('inf')
    best_state = None
    
    print("\n--- Starting Training ---")
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        
        loss = F.nll_loss(out, data.y)
        
        # Sanity Check: Divergence
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"!!! CRITICAL FAILURE: Model diverged at Epoch {epoch} !!!\n"
                               f"Loss is {loss.item()}. Likely causes: Learning rate too high, Exploding Gradients.")
            
        loss.backward()
        optimizer.step()
        
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = model.state_dict()
            
        if epoch % 10 == 0:
            print(f"[Epoch {epoch:03d}] Loss: {loss.item():.4f}")
            
    print("--- Training Complete ---\n")
    model.load_state_dict(best_state)
    return model


def prepare_data_object(G, attributes, cluster_labels):
    """Converts NetworkX/Dict data to PyG Data object."""
    
    # Sort nodes to ensure consistent ordering
    sorted_nodes = sorted(list(G.nodes()))
    node_to_idx = {node: i for i, node in enumerate(sorted_nodes)}
    
    # Features
    # Convert list of arrays to single array first for performance
    x = torch.tensor(np.array([attributes[n] for n in sorted_nodes]), dtype=torch.float)
    
    # Labels
    y = torch.tensor([cluster_labels[n] for n in sorted_nodes], dtype=torch.long)
    
    # Edges
    edge_index = []
    for u, v in G.edges():
        edge_index.append([node_to_idx[u], node_to_idx[v]])
        edge_index.append([node_to_idx[v], node_to_idx[u]]) # Undirected
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    data = Data(x=x, edge_index=edge_index, y=y)
    return data, node_to_idx


def add_newcomer_to_data(data, newcomer_attr, newcomer_edges, node_to_idx):
    """
    Adds a newcomer node to the PyG Data object for inductive inference.
    Returns a new Data object.
    """
    # 1. Append feature
    newcomer_x = torch.tensor(newcomer_attr, dtype=torch.float).unsqueeze(0) # (1, F)
    newcomer_x = newcomer_x.to(data.x.device)
    new_x = torch.cat([data.x, newcomer_x], dim=0)
    
    # 2. Newcomer Index
    newcomer_idx = data.num_nodes
    
    # 3. Append Edges
    new_edges = []
    for neighbor in newcomer_edges:
        if neighbor in node_to_idx:
            n_idx = node_to_idx[neighbor]
            new_edges.append([newcomer_idx, n_idx])
            new_edges.append([n_idx, newcomer_idx])
            
    if new_edges:
        new_edge_tensor = torch.tensor(new_edges, dtype=torch.long).t().contiguous()
        new_edge_tensor = new_edge_tensor.to(data.edge_index.device)
        new_edge_index = torch.cat([data.edge_index, new_edge_tensor], dim=1)
    else:
        new_edge_index = data.edge_index
        
    # Create new Data object (y is not needed for newcomer inference usually, but we can keep old y)
    # We don't have a label for newcomer yet (that's what we predict), so we can pad y or ignore
    new_data = Data(x=new_x, edge_index=new_edge_index, y=data.y)
    
    return new_data, newcomer_idx


def load_graph_from_dataset(dataset_path, trial_idx):
    """Loads a graph and metadata from the dataset directory."""
    import json
    dataset_path = Path(dataset_path)
    
    # Load metadata to get num_graphs
    with open(dataset_path / "metadata.json", "r") as f:
        metadata = json.load(f)
    
    num_graphs = metadata["num_graphs"]
    idx = trial_idx % num_graphs
    
    # Load Graph
    G = nx.read_edgelist(dataset_path / f"graph_{idx}.edgelist", nodetype=int)
    
    # Load Attributes
    attr_matrix = np.load(dataset_path / f"attributes_{idx}.npy")
    
    # Load Labels
    df_labels = pd.read_csv(dataset_path / f"cluster_labels_{idx}.csv")
    cluster_labels = dict(zip(df_labels.node, df_labels.cluster))
    
    # Map attributes to nodes
    sorted_nodes_from_labels = sorted(cluster_labels.keys())
    attributes = {node: attr_matrix[i] for i, node in enumerate(sorted_nodes_from_labels)}
    
    # Load Centroids
    centroids = np.load(dataset_path / "centroids.npy")
    
    return G, cluster_labels, attributes, centroids


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run experiments")
    parser.add_argument("--dataset", type=str, default="", help="Optional dataset subdir under data/ (e.g. sbm_baseline, reddit)")
    parser.add_argument("--trials", type=int, default=200, help="Trials per m value")
    args = parser.parse_args()

    if args.dataset.lower() == 'reddit':
        # Use reduced trials for Reddit (memory intensive)
        reddit_trials = min(args.trials, 30)  # Cap at 30 for memory
        print(f"=== Running Reddit Experiment with Causal Analysis ({reddit_trials} trials) ===")
        print("Note: Using memory-optimized settings")
        print("      - Subgraph limit: 200 nodes")
        print("      - Max neighbors for causal: 15")
        print("      - Chunk size: 4")
        print("      - Hidden channels: 32")
        results, causal_results = run_reddit_prediction_experiment(num_trials=reddit_trials)
        
        print("\n(Skipping Perturbation Experiment for Reddit due to graph size constraints)")
        
    elif args.dataset:
        dpath = BASE_DIR / "data" / args.dataset
        print(f"Running prediction experiment on dataset '{args.dataset}'...")
        run_prediction_experiment_on_dataset(dpath, num_trials=args.trials, results_prefix=args.dataset)
        
        print("\nRunning perturbation experiment...")
        run_perturbation_experiment(num_trials=args.trials, dataset_name=args.dataset)
        
        print("\nRunning causal analysis...")
        run_causal_analysis(num_trials=args.trials, dataset_path=dpath, dataset_type='file')
        
    else:
        print("Running prediction experiment (synthetic on-the-fly)...")
        run_prediction_experiment(num_trials=args.trials)

        print("\nRunning perturbation experiment (synthetic)...")
        run_perturbation_experiment(num_trials=args.trials, dataset_name="synthetic")
        
        print("\nRunning causal analysis (synthetic)...")
        run_causal_analysis(num_trials=args.trials, dataset_type='synthetic')
