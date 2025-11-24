"""Newcomer generation utilities.

Provides a helper to synthesize a newcomer node with an attribute vector
and a set of prospective edges, optionally specifying its true cluster.
"""
import numpy as np
import random


def generate_newcomer(
    G,
    centroids,
    cluster_labels,
    true_cluster=None,
    num_edges: int = 10,
    attr_noise: float = 0.1,
    edge_noise: float = 0.2,
):
    """Generate a synthetic newcomer for an existing clustered graph.

    The newcomer's attribute vector is sampled from the chosen cluster's
    centroid with Gaussian noise. Its prospective edges are formed with a
    mixture of intra-cluster and cross-cluster targets controlled by
    ``edge_noise``.

    Args:
        G (networkx.Graph): Existing graph; only its node set is used.
        centroids (np.ndarray): Shape ``(num_clusters, attr_dim)`` cluster
            attribute centroids.
        cluster_labels (dict[int, int]): Mapping node -> cluster id.
        true_cluster (int | None): If provided fixes the newcomer's true
            cluster; otherwise one is sampled uniformly from available
            clusters.
        num_edges (int): Total number of edges the newcomer will form.
        attr_noise (float): Standard deviation of Gaussian noise added to
            the centroid for attribute generation.
        edge_noise (float): Probability that a given edge is cross-cluster
            (i.e., connects outside the newcomer's true cluster).

    Returns:
        tuple: ``(attr, edges, true_cluster)`` where:
            - ``attr`` (np.ndarray): Attribute vector of length ``attr_dim``.
            - ``edges`` (list[int]): Node IDs in ``G`` the newcomer will
              connect to.
            - ``true_cluster`` (int): The newcomer's ground-truth cluster id.
    """
    unique_clusters = sorted(set(cluster_labels.values()))

    if true_cluster is None:
        true_cluster = random.choice(unique_clusters)

    # Attribute from centroid + noise
    attr = centroids[true_cluster] + attr_noise * np.random.randn(
        centroids.shape[1]
    )

    # Candidate nodes inside and outside the true cluster
    nodes_in_cluster = [n for n, c in cluster_labels.items() if c == true_cluster]
    nodes_other = [n for n, c in cluster_labels.items() if c != true_cluster]

    edges = []
    for _ in range(num_edges):
        if random.random() > edge_noise:
            chosen = random.choice(nodes_in_cluster)
        else:
            chosen = random.choice(nodes_other)
        edges.append(chosen)

    return attr, edges, true_cluster
