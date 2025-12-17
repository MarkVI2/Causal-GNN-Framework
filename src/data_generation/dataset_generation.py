"""Dataset generation utilities for multiple experiment corpora.

Generates and persists collections of graphs and associated metadata for:
  1. Generic SBM baseline dataset (homogeneous cluster sizes)
  2. Organization onboarding dataset (heterogeneous department sizes)

Storage layout (per dataset directory):
    metadata.json
    centroids.npy
    graph_<i>.edgelist
    attributes_<i>.npy          (shape: [num_nodes, attr_dim])
    cluster_labels_<i>.csv      (columns: node, cluster)

Loader returns Python objects ready for prediction and perturbation code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
import numpy as np
import networkx as nx
import pandas as pd

from .generate_graph import generate_clustered_graph


def _save_single_graph(
    base_dir: Path,
    idx: int,
    G: nx.Graph,
    cluster_labels: dict,
    attributes: dict,
):
    """Persist one graph and its node-level data."""
    nx.write_edgelist(G, base_dir / f"graph_{idx}.edgelist", data=False)

    # Stack attributes into array with node ordering ascending
    nodes_sorted = sorted(attributes.keys())
    attr_matrix = np.vstack([attributes[n] for n in nodes_sorted])
    np.save(base_dir / f"attributes_{idx}.npy", attr_matrix)

    # Cluster labels CSV
    df_labels = pd.DataFrame({"node": nodes_sorted, "cluster": [cluster_labels[n] for n in nodes_sorted]})
    df_labels.to_csv(base_dir / f"cluster_labels_{idx}.csv", index=False)


def generate_sbm_dataset(
    output_dir: Path,
    num_graphs: int = 25,
    num_clusters: int = 3,
    size_per_cluster: int = 300,
    p_in: float = 0.15,
    p_out: float = 0.01,
    attr_dim: int = 5,
    noise: float = 0.1,
):
    """Generate and save an SBM baseline dataset.

    Args:
        output_dir: Target directory (created if missing).
        num_graphs: Number of graphs to generate.
        num_clusters: Number of clusters.
        size_per_cluster: Uniform size per cluster.
        p_in: Intra-cluster edge probability.
        p_out: Inter-cluster edge probability.
        attr_dim: Attribute vector dimension.
        noise: Attribute generation noise.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = [size_per_cluster] * num_clusters

    # Centroids are shared across graphs for comparability
    centroids = np.random.randn(num_clusters, attr_dim)
    np.save(output_dir / "centroids.npy", centroids)

    metadata = {
        "dataset_type": "sbm_baseline",
        "num_graphs": num_graphs,
        "num_clusters": num_clusters,
        "sizes": sizes,
        "p_in": p_in,
        "p_out": p_out,
        "attr_dim": attr_dim,
        "noise": noise,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    for i in range(num_graphs):
        G, cluster_labels, attributes, _ = generate_clustered_graph(
            num_clusters=num_clusters,
            sizes=sizes,
            p_in=p_in,
            p_out=p_out,
            attr_dim=attr_dim,
            noise=noise,
        )
        _save_single_graph(output_dir, i, G, cluster_labels, attributes)


def generate_org_onboarding_dataset(
    output_dir: Path,
    num_graphs: int = 25,
    department_sizes=None,
    p_in: float = 0.12,
    p_out: float = 0.02,
    attr_dim: int = 6,
    noise: float = 0.12,
):
    """Generate and save a heterogeneous organization onboarding dataset.

    Departments (clusters) emulate real functional groups (Engineering, Sales,
    Marketing, HR, Support) with differing sizes.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if department_sizes is None:
        # Engineering, Sales, Marketing, HR, Support
        department_sizes = [250, 150, 120, 80, 100]
    num_clusters = len(department_sizes)

    centroids = np.random.randn(num_clusters, attr_dim)
    np.save(output_dir / "centroids.npy", centroids)

    metadata = {
        "dataset_type": "org_onboarding",
        "num_graphs": num_graphs,
        "departments": ["Engineering", "Sales", "Marketing", "HR", "Support"],
        "sizes": department_sizes,
        "p_in": p_in,
        "p_out": p_out,
        "attr_dim": attr_dim,
        "noise": noise,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    for i in range(num_graphs):
        G, cluster_labels, attributes, _ = generate_clustered_graph(
            num_clusters=num_clusters,
            sizes=department_sizes,
            p_in=p_in,
            p_out=p_out,
            attr_dim=attr_dim,
            noise=noise,
        )
        _save_single_graph(output_dir, i, G, cluster_labels, attributes)


def load_dataset(dataset_dir: Path) -> List[Tuple[nx.Graph, dict, dict, np.ndarray]]:
    """Load all graphs from a persisted dataset directory.

    Returns list of tuples (G, cluster_labels, attributes_dict, centroids).
    """
    with open(dataset_dir / "metadata.json") as f:
        metadata = json.load(f)
    centroids = np.load(dataset_dir / "centroids.npy")

    graphs = []
    for edgelist_file in sorted(dataset_dir.glob("graph_*.edgelist")):
        idx = int(edgelist_file.stem.split("_")[-1])
        G = nx.read_edgelist(edgelist_file, nodetype=int)
        # ensure undirected
        G = nx.Graph(G)
        labels_df = pd.read_csv(dataset_dir / f"cluster_labels_{idx}.csv")
        cluster_labels = dict(zip(labels_df["node"], labels_df["cluster"]))
        attr_matrix = np.load(dataset_dir / f"attributes_{idx}.npy")
        nodes_sorted = sorted(cluster_labels.keys())
        attributes = {n: attr_matrix[i] for i, n in enumerate(nodes_sorted)}
        graphs.append((G, cluster_labels, attributes, centroids))
    return graphs


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "data"
    sbm_path = base / "sbm_baseline"
    org_path = base / "org_onboarding"
    print("Generating SBM baseline dataset...")
    generate_sbm_dataset(sbm_path)
    print("Generating organization onboarding dataset...")
    generate_org_onboarding_dataset(org_path)
    print("Datasets generated in", base)