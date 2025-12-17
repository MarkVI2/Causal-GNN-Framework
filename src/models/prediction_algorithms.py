"""Cluster prediction algorithms for newcomer assignment.

Implements several baseline and heuristic strategies:
- Prior (largest cluster)
- Attribute centroid similarity (cosine)
- k-NN in attribute space
- Neighbor majority (edge-only)
- Hybrid (agreement / preference for neighbor signal)
"""
from sklearn.metrics.pairwise import cosine_similarity
import torch
import numpy as np


def predict_prior(cluster_sizes: dict) -> np.ndarray:
    """Predict cluster affinity based on cluster sizes (prior).

    Args:
        cluster_sizes (dict[int, int]): Mapping cluster id -> size.

    Returns:
        np.ndarray: Affinity vector (probabilities) proportional to cluster sizes.
    """
    total = sum(cluster_sizes.values())
    num_clusters = len(cluster_sizes)
    probs = np.zeros(num_clusters)
    for c, size in cluster_sizes.items():
        probs[c] = size / total
    return probs


def predict_attribute_centroid(attr, centroids) -> np.ndarray:
    """Predict cluster affinity via cosine similarity to attribute centroids.

    Args:
        attr (np.ndarray): Newcomer attribute vector (shape ``(d,)``).
        centroids (np.ndarray): Centroid matrix (``num_clusters x d``).

    Returns:
        np.ndarray: Affinity vector (softmax of cosine similarities).
    """
    sims = cosine_similarity([attr], centroids)[0]
    # Softmax to convert similarities to probabilities
    exp_sims = np.exp(sims)
    return exp_sims / np.sum(exp_sims)


def predict_knn_attribute(attr, attributes, cluster_labels, k: int = 5, num_clusters: int = None) -> np.ndarray:
    """Perform k-NN classification in attribute space.

    Computes Euclidean distances to all existing nodes, selects the ``k``
    nearest, and returns the vote distribution among them.

    Args:
        attr (np.ndarray): Newcomer attribute vector.
        attributes (dict[int, np.ndarray]): Mapping node -> attribute vector.
        cluster_labels (dict[int, int]): Node -> cluster id.
        k (int): Number of neighbors.
        num_clusters (int, optional): Total number of clusters. If None, inferred as
            max(labels) + 1 to avoid index errors when subgraph has sparse labels.

    Returns:
        np.ndarray: Affinity vector (fraction of votes per cluster).
    """
    dists = {node: np.linalg.norm(attr - attributes[node]) for node in attributes}
    nearest = sorted(dists, key=dists.get)[:k]

    if num_clusters is None:
        # Use max+1 instead of len(set()) to handle sparse label subsets
        num_clusters = max(cluster_labels.values()) + 1
    votes = np.zeros(num_clusters)
    
    for n in nearest:
        c = cluster_labels[n]
        votes[c] += 1

    # Normalize to get probabilities
    if k > 0:
        return votes / k
    return np.ones(num_clusters) / num_clusters


def predict_neighbor_majority(neighbors, cluster_labels, num_clusters=None) -> np.ndarray:
    """Predict cluster affinity by majority vote among observed neighbors.

    Falls back to uniform distribution if ``neighbors`` is empty.

    Args:
        neighbors (Sequence[int]): Node IDs connected to the newcomer.
        cluster_labels (dict[int, int]): Existing node -> cluster mapping.
        num_clusters (int | None): Total number of clusters. If None, inferred from labels.

    Returns:
        np.ndarray: Affinity vector (fraction of neighbor connections per cluster).
    """
    if num_clusters is None:
        num_clusters = len(set(cluster_labels.values()))
        
    if not neighbors:
        # Fallback to uniform if no neighbors (or could use prior)
        return np.ones(num_clusters) / num_clusters

    votes = np.zeros(num_clusters)
    for n in neighbors:
        c = cluster_labels[n]
        votes[c] += 1

    total_votes = len(neighbors)
    return votes / total_votes


def predict_hybrid(attr, centroids, neighbors, cluster_labels) -> np.ndarray:
    """Hybrid prediction combining attribute and neighbor signals.

    Logic:
        1. Compute attribute-based centroid affinity.
        2. Compute neighbor majority affinity.
        3. Average the two probability distributions.
    """
    probs_attr = predict_attribute_centroid(attr, centroids)
    probs_neigh = predict_neighbor_majority(neighbors, cluster_labels, num_clusters=len(centroids))

    # Simple average of the two signals
    return (probs_attr + probs_neigh) / 2



def predict_gnn(model, G, attributes, newcomer_id, newcomer_attrs, newcomer_edges):
    """
    Predict cluster affinity vector for a newcomer using a pre-trained GraphSAGE model inductively.
    
    Args:
        model (torch.nn.Module): Trained GraphSAGE model.
        G (networkx.Graph): The original training graph.
        attributes (dict): Attributes of nodes in G.
        newcomer_id (int): ID of the newcomer node.
        newcomer_attrs (np.ndarray): Attributes of the newcomer.
        newcomer_edges (list): List of neighbors of the newcomer in G.
        
    Returns:
        np.ndarray: Affinity vector (probabilities) for the newcomer.
    """
    model.eval()
    device = next(model.parameters()).device
    
    # Reconstruct data for inference including the newcomer
    sorted_nodes = sorted(attributes.keys())
    node_to_idx = {node: i for i, node in enumerate(sorted_nodes)}
    
    # Features: Existing + Newcomer
    x_data = [attributes[n] for n in sorted_nodes]
    x_data.append(newcomer_attrs)
    x = torch.tensor(np.array(x_data), dtype=torch.float).to(device)
    
    newcomer_idx = len(sorted_nodes)
    node_to_idx[newcomer_id] = newcomer_idx
    
    # Edges: Existing + Newcomer edges
    src = []
    dst = []
    
    # Existing edges
    for u, v in G.edges():
        if u in node_to_idx and v in node_to_idx:
            idx_u, idx_v = node_to_idx[u], node_to_idx[v]
            src.extend([idx_u, idx_v])
            dst.extend([idx_v, idx_u])
            
    # Newcomer edges
    for neighbor in newcomer_edges:
        if neighbor in node_to_idx:
            idx_neighbor = node_to_idx[neighbor]
            src.extend([newcomer_idx, idx_neighbor])
            dst.extend([idx_neighbor, newcomer_idx])
            
    edge_index = torch.tensor([src, dst], dtype=torch.long).to(device)
    
    # Forward pass
    with torch.no_grad():
        out = model(x, edge_index)
        # Get prediction for the newcomer (last node)
        pred_logits = out[newcomer_idx]
        # Convert log_softmax to probabilities (affinity vector)
        probs = torch.exp(pred_logits)
        
    return probs.cpu().numpy()