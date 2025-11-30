import torch
from torch_geometric.datasets import Reddit
from torch_geometric.utils import k_hop_subgraph, to_networkx
from torch_geometric.loader import NeighborLoader
from torch_geometric.data import Data
import numpy as np
import random
import networkx as nx
import os
import shutil
from pathlib import Path

class RedditAdapter:
    def __init__(self, root='data/Reddit'):
        print("Loading Reddit dataset... (this may take a while)")
        
        # Integrity Check
        raw_dir = Path(root) / 'raw'
        zip_file = raw_dir / 'reddit.zip'
        
        if zip_file.exists():
            # Check if file is too small (likely corrupted download)
            # Reddit zip is approx 1.2GB. Let's check if it's < 100MB
            if zip_file.stat().st_size < 100 * 1024 * 1024:
                print(f"Warning: Found corrupted/incomplete Reddit zip ({zip_file.stat().st_size} bytes). Deleting...")
                os.remove(zip_file)
            else:
                # Try to open it to verify it's a valid zip
                import zipfile
                try:
                    with zipfile.ZipFile(zip_file, 'r') as z:
                        if z.testzip() is not None:
                            raise zipfile.BadZipFile("Bad CRC")
                except zipfile.BadZipFile:
                    print("Warning: Reddit zip file is corrupted. Deleting...")
                    os.remove(zip_file)

        self.dataset = Reddit(root=root)
        self.data = self.dataset[0]
        self.num_classes = self.dataset.num_classes
        print("Reddit dataset loaded.")
        
    def get_train_loader(self, batch_size=1024, num_neighbors=[25, 10]):
        """Returns a NeighborLoader for training on the train mask."""
        return NeighborLoader(
            self.data,
            num_neighbors=num_neighbors,
            batch_size=batch_size,
            input_nodes=self.data.train_mask,
            shuffle=True,
            num_workers=0
        )

    def sample_reddit_newcomer(self, m_edges, split='test'):
        """
        Samples a newcomer from the specified split.
        
        Args:
            m_edges (int): Number of edges to reveal (Cold Start simulation).
            split (str): 'train', 'val', or 'test'.
            
        Returns:
            newcomer_idx (int): The ID of the sampled node in the original graph.
            attr (np.ndarray): The attribute vector of the newcomer.
            sampled_edges (list): List of neighbor IDs (simulated observed edges).
            true_label (int): The ground truth class label.
            all_true_edges (list): All ground truth neighbor IDs.
        """
        if split == 'test':
            mask = self.data.test_mask
        elif split == 'train':
            mask = self.data.train_mask
        else:
            mask = self.data.val_mask
            
        candidate_nodes = mask.nonzero(as_tuple=False).view(-1)
        # Randomly select one node
        newcomer_idx = candidate_nodes[torch.randint(0, candidate_nodes.size(0), (1,)).item()].item()
        
        # Get all ground truth edges for this node
        row, col = self.data.edge_index
        # Find neighbors where the node is the source
        # (Reddit is undirected, so (u,v) and (v,u) both exist)
        mask_neighbors = (row == newcomer_idx)
        true_neighbors = col[mask_neighbors].tolist()
        
        # Cold Start Simulation: Sample m edges
        if len(true_neighbors) <= m_edges:
            sampled_edges = true_neighbors
        else:
            sampled_edges = random.sample(true_neighbors, m_edges)
            
        attr = self.data.x[newcomer_idx].numpy()
        true_label = self.data.y[newcomer_idx].item()
        
        return newcomer_idx, attr, sampled_edges, true_label, true_neighbors

    def get_local_context(self, newcomer_idx, sampled_edges, hops=2):
        """
        Extracts a k-hop subgraph around the newcomer, but enforces the 'Cold Start' constraint
        by only including the 'sampled_edges' for the newcomer.
        
        Args:
            newcomer_idx (int): The ID of the newcomer.
            sampled_edges (list): The list of allowed neighbors for the newcomer.
            hops (int): Number of hops for the subgraph.
            
        Returns:
            G_sub (networkx.Graph): The local subgraph (NetworkX format).
            newcomer_sub_idx (int): The ID of the newcomer in G_sub.
            sub_to_orig (dict): Mapping from subgraph node IDs to original graph IDs.
            attributes_sub (dict): Attributes for nodes in the subgraph.
            labels_sub (dict): Labels for nodes in the subgraph.
        """
        # 1. Identify the nodes involved in the k-hop neighborhood of the newcomer
        # We start with the newcomer and its *sampled* neighbors (not all true neighbors)
        # But k_hop_subgraph works on the full edge_index. 
        # If we use the full edge_index, we get the full neighborhood (cheating).
        # So we should probably find neighbors of the sampled_edges recursively?
        # OR: Use k_hop_subgraph on the full graph, then filter edges in the result.
        
        # Let's use k_hop_subgraph on the full graph to get the "potential" context,
        # then we will construct the NetworkX graph and remove the forbidden edges.
        
        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            node_idx=newcomer_idx, 
            num_hops=hops, 
            edge_index=self.data.edge_index,
            relabel_nodes=True
        )
        
        # subset: original node IDs in the subgraph
        # edge_index: edges between these nodes (remapped to 0..len(subset)-1)
        # mapping: index of newcomer_idx in subset
        
        newcomer_sub_idx = mapping.item()
        
        # Create PyG Data for subgraph
        x_sub = self.data.x[subset]
        y_sub = self.data.y[subset]
        
        # Convert to NetworkX
        # We use to_networkx. It handles attributes if we pass them.
        # But passing tensor attributes to NetworkX might be heavy if we just need them for calculation.
        # Let's keep attributes separate or put them in the graph.
        # The heuristics need attributes.
        
        sub_data = Data(edge_index=edge_index, num_nodes=len(subset))
        G_sub = to_networkx(sub_data, to_undirected=True)
        
        # Now, enforce Cold Start:
        # The newcomer (newcomer_sub_idx) should ONLY be connected to nodes in sampled_edges.
        # We need to map sampled_edges (original IDs) to subgraph IDs.
        
        # Create a map from original ID to subgraph ID
        orig_to_sub = {original_id.item(): sub_id for sub_id, original_id in enumerate(subset)}
        
        # Identify allowed neighbors in subgraph
        allowed_neighbors_sub = set()
        for n_orig in sampled_edges:
            if n_orig in orig_to_sub:
                allowed_neighbors_sub.add(orig_to_sub[n_orig])
        
        # Get current neighbors of newcomer in G_sub
        current_neighbors = list(G_sub.neighbors(newcomer_sub_idx))
        
        # Remove edges that are not allowed
        for n_sub in current_neighbors:
            if n_sub not in allowed_neighbors_sub:
                if G_sub.has_edge(newcomer_sub_idx, n_sub):
                    G_sub.remove_edge(newcomer_sub_idx, n_sub)
                    
        # Prepare attributes and labels dicts
        attributes_sub = {i: x_sub[i].numpy() for i in range(len(subset))}
        labels_sub = {i: y_sub[i].item() for i in range(len(subset))}
        
        # Also return mapping to original IDs if needed
        sub_to_orig = {sub_id: orig_id.item() for sub_id, orig_id in enumerate(subset)}
        
        return G_sub, newcomer_sub_idx, sub_to_orig, attributes_sub, labels_sub
