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
import gc

class RedditAdapter:
    """
    Adapter for loading and processing the Reddit dataset for cold-start experiments.
    
    Memory Optimization Notes:
    - Uses NeighborLoader for mini-batch training (avoids loading full graph)
    - Limits subgraph sizes with max_nodes parameter
    - Provides get_local_context_lite() as NetworkX-free alternative
    - Aggressive garbage collection after large operations
    """
    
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
        
    def get_train_loader(self, batch_size=1024, num_neighbors=[15, 10]):
        """Returns a NeighborLoader for training on the train mask.
        
        Args:
            batch_size: Number of target nodes per batch. Reduced default for memory.
            num_neighbors: Neighbors to sample at each hop. Reduced for memory efficiency.
        """
        # Calculate total number of batches for progress bar
        num_train_nodes = self.data.train_mask.sum().item()
        self.num_train_batches = (num_train_nodes + batch_size - 1) // batch_size
        
        return NeighborLoader(
            self.data,
            num_neighbors=num_neighbors,
            batch_size=batch_size,
            input_nodes=self.data.train_mask,
            shuffle=True,
            num_workers=0  # Keep at 0 to avoid memory duplication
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

    def get_local_context(self, newcomer_idx, sampled_edges, hops=2, max_nodes=500):
        """
        Extracts a k-hop subgraph around the newcomer, but enforces the 'Cold Start' constraint
        by only including the 'sampled_edges' for the newcomer.
        
        Args:
            newcomer_idx (int): The ID of the newcomer.
            sampled_edges (list): The list of allowed neighbors for the newcomer.
            hops (int): Number of hops for the subgraph.
            max_nodes (int): Maximum number of nodes in subgraph (memory optimization).
            
        Returns:
            G_sub (networkx.Graph): The local subgraph (NetworkX format).
            newcomer_sub_idx (int): The ID of the newcomer in G_sub.
            sub_to_orig (dict): Mapping from subgraph node IDs to original graph IDs.
            attributes_sub (dict): Attributes for nodes in the subgraph.
            labels_sub (dict): Labels for nodes in the subgraph.
        """
        # Use k_hop_subgraph on the full graph to get the "potential" context,
        # then filter edges and limit size for memory efficiency.
        
        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            node_idx=newcomer_idx, 
            num_hops=hops, 
            edge_index=self.data.edge_index,
            relabel_nodes=True
        )
        
        # Memory optimization: limit subgraph size
        if len(subset) > max_nodes:
            # Keep newcomer and sampled neighbors, then random sample the rest
            newcomer_sub_idx_temp = mapping.item()
            orig_to_sub_temp = {original_id.item(): sub_id for sub_id, original_id in enumerate(subset)}
            
            # Must-keep nodes: newcomer + sampled edges
            must_keep_sub = {newcomer_sub_idx_temp}
            for n_orig in sampled_edges:
                if n_orig in orig_to_sub_temp:
                    must_keep_sub.add(orig_to_sub_temp[n_orig])
            
            # Sample remaining nodes
            other_nodes = [i for i in range(len(subset)) if i not in must_keep_sub]
            remaining_slots = max_nodes - len(must_keep_sub)
            if remaining_slots > 0 and other_nodes:
                sampled_others = random.sample(other_nodes, min(remaining_slots, len(other_nodes)))
                keep_nodes = sorted(list(must_keep_sub) + sampled_others)
            else:
                keep_nodes = sorted(list(must_keep_sub))
            
            # Re-extract with limited nodes
            subset = subset[keep_nodes]
            # Rebuild edge_index for kept nodes
            old_to_new = {old: new for new, old in enumerate(keep_nodes)}
            keep_set = set(keep_nodes)
            new_src, new_dst = [], []
            for i in range(edge_index.size(1)):
                s, d = edge_index[0, i].item(), edge_index[1, i].item()
                if s in keep_set and d in keep_set:
                    new_src.append(old_to_new[s])
                    new_dst.append(old_to_new[d])
            edge_index = torch.tensor([new_src, new_dst], dtype=torch.long)
            mapping = torch.tensor([old_to_new[newcomer_sub_idx_temp]])
        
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
        
        # Memory cleanup
        del x_sub, y_sub
        gc.collect()
        
        return G_sub, newcomer_sub_idx, sub_to_orig, attributes_sub, labels_sub

    def get_local_context_lite(self, newcomer_idx, sampled_edges, hops=2, max_nodes=300):
        """
        Memory-efficient alternative to get_local_context that returns PyG Data directly.
        Avoids NetworkX conversion which is very memory-heavy.
        
        Args:
            newcomer_idx (int): The ID of the newcomer.
            sampled_edges (list): The list of allowed neighbors for the newcomer.
            hops (int): Number of hops for the subgraph.
            max_nodes (int): Maximum nodes in subgraph.
            
        Returns:
            data_sub (Data): PyG Data object for the subgraph.
            newcomer_sub_idx (int): The ID of the newcomer in the subgraph.
            neighbors_sub (list): List of neighbor indices in the subgraph.
        """
        subset, edge_index, mapping, _ = k_hop_subgraph(
            node_idx=newcomer_idx, 
            num_hops=hops, 
            edge_index=self.data.edge_index,
            relabel_nodes=True
        )
        
        newcomer_sub_idx = mapping.item()
        orig_to_sub = {original_id.item(): sub_id for sub_id, original_id in enumerate(subset)}
        
        # Memory optimization: limit subgraph size
        if len(subset) > max_nodes:
            must_keep_sub = {newcomer_sub_idx}
            for n_orig in sampled_edges:
                if n_orig in orig_to_sub:
                    must_keep_sub.add(orig_to_sub[n_orig])
            
            other_nodes = [i for i in range(len(subset)) if i not in must_keep_sub]
            remaining_slots = max_nodes - len(must_keep_sub)
            if remaining_slots > 0 and other_nodes:
                sampled_others = random.sample(other_nodes, min(remaining_slots, len(other_nodes)))
                keep_nodes = sorted(list(must_keep_sub) + sampled_others)
            else:
                keep_nodes = sorted(list(must_keep_sub))
            
            old_to_new = {old: new for new, old in enumerate(keep_nodes)}
            subset = subset[keep_nodes]
            
            keep_set = set(keep_nodes)
            new_src, new_dst = [], []
            for i in range(edge_index.size(1)):
                s, d = edge_index[0, i].item(), edge_index[1, i].item()
                if s in keep_set and d in keep_set:
                    new_src.append(old_to_new[s])
                    new_dst.append(old_to_new[d])
            edge_index = torch.tensor([new_src, new_dst], dtype=torch.long)
            newcomer_sub_idx = old_to_new[newcomer_sub_idx]
            orig_to_sub = {original_id.item(): sub_id for sub_id, original_id in enumerate(subset)}
        
        # Enforce cold-start: remove disallowed edges from newcomer
        allowed_neighbors_sub = set()
        for n_orig in sampled_edges:
            if n_orig in orig_to_sub:
                allowed_neighbors_sub.add(orig_to_sub[n_orig])
        
        # Filter edge_index to remove disallowed newcomer edges
        keep_mask = torch.ones(edge_index.size(1), dtype=torch.bool)
        for i in range(edge_index.size(1)):
            s, d = edge_index[0, i].item(), edge_index[1, i].item()
            if s == newcomer_sub_idx and d not in allowed_neighbors_sub:
                keep_mask[i] = False
            elif d == newcomer_sub_idx and s not in allowed_neighbors_sub:
                keep_mask[i] = False
        
        edge_index = edge_index[:, keep_mask]
        
        # Build PyG Data
        x_sub = self.data.x[subset]
        y_sub = self.data.y[subset]
        
        data_sub = Data(
            x=x_sub,
            y=y_sub,
            edge_index=edge_index,
            num_nodes=len(subset)
        )
        
        neighbors_sub = list(allowed_neighbors_sub)
        
        return data_sub, newcomer_sub_idx, neighbors_sub
