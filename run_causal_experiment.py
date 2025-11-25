import argparse
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import networkx as nx
import json
from pathlib import Path
import warnings
import time

# Import project modules
from generate_graph import generate_clustered_graph
from generate_newcomer import generate_newcomer
from gnn_model import GraphSAGE
from causal_explainer import CausalGraphExplainer
from generate_paper_plots_and_diagrams import generate_all_artifacts

# Configuration
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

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
        
        # We only train on existing nodes (masking logic would go here if we had train/val split)
        # For this synthetic setup, we train on all nodes for simplicity or a subset
        # Assuming 'y' is cluster labels. We need to generate them if not in data object.
        # In generate_clustered_graph, we get cluster_labels dict.
        # We need to convert that to tensor y.
        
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

from torch_geometric.data import Data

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
    new_data = Data(x=new_x, edge_index=new_edge_index)
    
    return new_data, newcomer_idx

def run_experiment(num_trials=50, dataset_path=None):
    setup_environment()
    
    results = []
    
    print(f"Running Causal Experiment with {num_trials} trials...")
    if dataset_path:
        print(f"Loading data from: {dataset_path}")
    
    for trial in range(num_trials):
        try:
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
            # Vary m (edges) slightly or keep fixed? Prompt says "generating different newcomers/edges"
            # Let's pick a random m between 3 and 10
            m_edges = np.random.randint(3, 11)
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
    dataset_name = "Synthetic"
    if dataset_path:
        dataset_name = Path(dataset_path).name
    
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

def load_graph_from_dataset(dataset_path, trial_idx):
    """Loads a graph and metadata from the dataset directory."""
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
    # dataset_generation.py saves attributes sorted by node ID
    # We need to ensure we map them correctly.
    # The nodes in the graph might be a subset if some are isolated and not in edgelist?
    # But generate_clustered_graph usually returns connected components or full graph.
    # Let's assume the attributes file contains all nodes that are in cluster_labels.
    sorted_nodes_from_labels = sorted(cluster_labels.keys())
    attributes = {node: attr_matrix[i] for i, node in enumerate(sorted_nodes_from_labels)}
    
    # Load Centroids
    centroids = np.load(dataset_path / "centroids.npy")
    
    return G, cluster_labels, attributes, centroids

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Causal Graph Experiment")
    parser.add_argument("--trials", type=int, default=50, help="Number of Monte Carlo trials to run")
    parser.add_argument("--dataset", type=str, default=None, help="Path to dataset directory (e.g., data/org_onboarding)")
    args = parser.parse_args()
    
    run_experiment(num_trials=args.trials, dataset_path=args.dataset)
