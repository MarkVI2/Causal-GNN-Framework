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


def predict_prior(cluster_sizes: dict) -> int:
    """Predict cluster by selecting the largest cluster.

    Args:
        cluster_sizes (dict[int, int]): Mapping cluster id -> size.

    Returns:
        int: Cluster id with maximal size (ties resolved by ``max`` key order).
    """
    return max(cluster_sizes, key=cluster_sizes.get)


def predict_attribute_centroid(attr, centroids) -> int:
    """Predict cluster via cosine similarity to attribute centroids.

    Args:
        attr (np.ndarray): Newcomer attribute vector (shape ``(d,)``).
        centroids (np.ndarray): Centroid matrix (``num_clusters x d``).

    Returns:
        int: Index of centroid with highest cosine similarity.
    """
    sims = cosine_similarity([attr], centroids)[0]
    return int(np.argmax(sims))


def predict_knn_attribute(attr, attributes, cluster_labels, k: int = 5) -> int:
    """Perform k-NN classification in attribute space.

    Computes Euclidean distances to all existing nodes, selects the ``k``
    nearest, and returns the majority cluster among them.

    Args:
        attr (np.ndarray): Newcomer attribute vector.
        attributes (dict[int, np.ndarray]): Mapping node -> attribute vector.
        cluster_labels (dict[int, int]): Node -> cluster id.
        k (int): Number of neighbors.

    Returns:
        int: Majority cluster among the k nearest nodes.
    """
    dists = {node: np.linalg.norm(attr - attributes[node]) for node in attributes}
    nearest = sorted(dists, key=dists.get)[:k]

    votes = {}
    for n in nearest:
        c = cluster_labels[n]
        votes[c] = votes.get(c, 0) + 1

    return max(votes, key=votes.get)


def predict_neighbor_majority(neighbors, cluster_labels) -> int:
    """Predict cluster by majority vote among observed neighbors.

    Falls back to the prior-based prediction if ``neighbors`` is empty.

    Args:
        neighbors (Sequence[int]): Node IDs connected to the newcomer.
        cluster_labels (dict[int, int]): Existing node -> cluster mapping.

    Returns:
        int: Majority cluster id among neighbors or prior baseline if none.
    """
    if not neighbors:
        counts = {}
        for c in cluster_labels.values():
            counts[c] = counts.get(c, 0) + 1
        return predict_prior(counts)

    votes = {}
    for n in neighbors:
        c = cluster_labels[n]
        votes[c] = votes.get(c, 0) + 1

    return max(votes, key=votes.get)


def predict_hybrid(attr, centroids, neighbors, cluster_labels) -> int:
    """Hybrid prediction combining attribute and neighbor signals.

    Logic:
        1. Compute attribute-based centroid similarity prediction.
        2. Compute neighbor majority prediction (prior if no neighbors).
        3. If predictions agree, return that cluster.
        4. Otherwise, prefer neighbor-based prediction (edges as strong early signals).
    """
    pred_attr = predict_attribute_centroid(attr, centroids)
    pred_neigh = predict_neighbor_majority(neighbors, cluster_labels)

    if pred_attr == pred_neigh:
        return pred_attr
    return pred_neigh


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