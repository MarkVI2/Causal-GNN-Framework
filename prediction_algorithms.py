"""Cluster prediction algorithms for newcomer assignment.

Implements several baseline and heuristic strategies:
- Prior (largest cluster)
- Attribute centroid similarity (cosine)
- k-NN in attribute space
- Neighbor majority (edge-only)
- Hybrid (agreement / preference for neighbor signal)
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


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

    Args:
        attr (np.ndarray): Newcomer attribute vector.
        centroids (np.ndarray): Centroid matrix.
        neighbors (Sequence[int]): Observed neighbor node IDs.
        cluster_labels (dict[int, int]): Node -> cluster mapping.

    Returns:
        int: Selected cluster id.
    """
    pred_attr = predict_attribute_centroid(attr, centroids)
    pred_neighbors = predict_neighbor_majority(neighbors, cluster_labels)

    return pred_attr if pred_attr == pred_neighbors else pred_neighbors
