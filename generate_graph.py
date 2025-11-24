"""Synthetic clustered graph generation utilities.

Currently exposes a single helper `generate_clustered_graph` that creates
an SBM-style graph along with per-node attribute vectors sampled around
cluster-specific centroids.
"""

import numpy as np
import networkx as nx


def generate_clustered_graph(
    num_clusters: int = 3,
    sizes=None,
    p_in: float = 0.15,
    p_out: float = 0.01,
    attr_dim: int = 5,
    noise: float = 0.1,
):
    """Generate a synthetic clustered graph using a Stochastic Block Model.

    Each cluster is assigned a random attribute centroid in ``R^{attr_dim}``.
    Node attribute vectors are sampled as ``centroid + noise * N(0, I)``.

    Args:
        num_clusters (int): Number of clusters (blocks) to generate.
        sizes (Sequence[int] | None): Sizes per cluster. If ``None`` uses
            ``[300] * num_clusters``.
        p_in (float): Intra-cluster edge probability.
        p_out (float): Inter-cluster edge probability.
        attr_dim (int): Dimensionality of attribute vectors.
        noise (float): Standard deviation of Gaussian noise added to
            centroids for node attributes.

    Returns:
        tuple: ``(G, cluster_labels, attributes, centroids)`` where:
            - ``G`` (networkx.Graph): Generated stochastic block model.
            - ``cluster_labels`` (dict[int, int]): Node -> cluster id.
            - ``attributes`` (dict[int, np.ndarray]): Node -> attribute vector.
            - ``centroids`` (np.ndarray): Shape ``(num_clusters, attr_dim)``.
    """
    if sizes is None:
        sizes = [300] * num_clusters

    # SBM block probability matrix
    probs = [
        [p_in if i == j else p_out for j in range(num_clusters)]
        for i in range(num_clusters)
    ]

    G = nx.stochastic_block_model(sizes, probs)

    # Create cluster attribute centroids
    centroids = np.random.randn(num_clusters, attr_dim)

    attributes = {}
    cluster_labels = {}

    start = 0
    for c in range(num_clusters):
        end = start + sizes[c]
        for node in range(start, end):
            attributes[node] = centroids[c] + noise * np.random.randn(attr_dim)
            cluster_labels[node] = c
        start = end

    return G, cluster_labels, attributes, centroids
