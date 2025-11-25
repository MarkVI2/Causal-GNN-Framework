"""Experiment runner for prediction and perturbation analyses.

This module orchestrates two experiment families:

1. Prediction experiment (`run_prediction_experiment`): evaluates several
    newcomer cluster assignment strategies (prior, centroid similarity,
    k-NN in attribute space, neighbor majority, and a hybrid) across
    varying numbers of observed edges.
2. Perturbation experiment (`run_perturbation_experiment`): measures the
    change in graph modularity after onboarding a newcomer with true
    edges revealed.

Artifacts saved:
  - CSV of accuracies per method and observed edge count.
  - PNG plot of accuracy vs observed edges.
  - CSV of perturbation modularity statistics.
  - Histogram + scatter plots illustrating modularity changes.

Both functions return in-memory representations (nested dict or DataFrame)
for further downstream analysis or testing.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from generate_graph import generate_clustered_graph
from dataset_generation import load_dataset
from generate_newcomer import generate_newcomer
from prediction_algorithms import (
    predict_prior,
    predict_attribute_centroid,
    predict_knn_attribute,
    predict_neighbor_majority,
    predict_hybrid,
    predict_gnn,
)
from gnn_trainer import train_gnn
from evaluation import evaluate, results_to_dataframe
from perturbation import onboarding_modularity_change


BASE_DIR = Path(__file__).resolve().parent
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
            # Take argmax to get the hard cluster assignment for evaluation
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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run experiments")
    parser.add_argument("--dataset", type=str, default="", help="Optional dataset subdir under data/ (e.g. sbm_baseline)")
    parser.add_argument("--trials", type=int, default=200, help="Trials per m value")
    args = parser.parse_args()

    if args.dataset:
        dpath = BASE_DIR / "data" / args.dataset
        print(f"Running prediction experiment on dataset '{args.dataset}'...")
        run_prediction_experiment_on_dataset(dpath, num_trials=args.trials, results_prefix=args.dataset)
        dataset_name = args.dataset
    else:
        print("Running prediction experiment (synthetic on-the-fly)...")
        run_prediction_experiment(num_trials=args.trials)
        dataset_name = "synthetic"

    print("\nRunning perturbation experiment (synthetic)...")
    run_perturbation_experiment(num_trials=args.trials, dataset_name=dataset_name)
