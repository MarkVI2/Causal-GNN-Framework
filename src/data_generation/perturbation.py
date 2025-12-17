"""Graph perturbation utilities for modularity analysis.

Provides helpers to add a newcomer node to an existing graph and measure
modularity changes given its cluster assignment and neighbor edges.
"""
import networkx as nx


def add_newcomer_to_graph(G, newcomer_id, neighbors):
    """Return a shallow copy of ``G`` with a newcomer node and edges.

    Args:
        G (networkx.Graph): Original graph.
        newcomer_id (int): Identifier for the new node (should not already
            exist in ``G``).
        neighbors (Iterable[int]): Node IDs in ``G`` to connect to.

    Returns:
        networkx.Graph: Copied graph with the newcomer and its edges.
    """
    G_new = G.copy()
    G_new.add_node(newcomer_id)
    for n in neighbors:
        G_new.add_edge(newcomer_id, n)
    return G_new


def compute_modularity(G, cluster_labels):
    """Compute modularity for a graph given explicit cluster labels.

    Args:
        G (networkx.Graph): Input graph.
        cluster_labels (dict[int, int]): Mapping node -> cluster id.

    Returns:
        float: Modularity score using the provided partition.
    """
    max_cluster_id = max(cluster_labels.values())
    communities = [[] for _ in range(max_cluster_id + 1)]
    for node, c in cluster_labels.items():
        communities[c].append(node)

    communities = [comm for comm in communities if comm]
    return nx.community.modularity(G, communities)


def onboarding_modularity_change(
    G,
    cluster_labels,
    newcomer_cluster,
    neighbors,
):
    """Compute modularity before and after newcomer onboarding.

    Args:
        G (networkx.Graph): Original graph.
        cluster_labels (dict[int, int]): Existing node -> cluster mapping.
        newcomer_cluster (int): Cluster id assigned to the newcomer.
        neighbors (Iterable[int]): Nodes the newcomer connects to.

    Returns:
        tuple: ``(q_before, q_after, delta_q)`` modularity values where
            ``delta_q = q_after - q_before``.
    """
    q_before = compute_modularity(G, cluster_labels)

    newcomer_id = max(G.nodes) + 1
    extended_labels = dict(cluster_labels)
    extended_labels[newcomer_id] = newcomer_cluster

    G_after = add_newcomer_to_graph(G, newcomer_id, neighbors)
    q_after = compute_modularity(G_after, extended_labels)

    return q_before, q_after, q_after - q_before
