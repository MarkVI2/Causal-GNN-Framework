import torch
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np
import os
from .gnn_model import GraphSAGE
from tqdm import tqdm

def get_optimal_device():
    """Determine the best available device for training."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')

def train_gnn(G, attributes, cluster_labels, num_classes, hidden_channels=16, epochs=50, lr=0.01, verbose=False):
    """
    Trains a GraphSAGE model on the provided NetworkX graph.
    
    Args:
        G (networkx.Graph): The training graph.
        attributes (dict): Node attributes {node_id: np.ndarray}.
        cluster_labels (dict): Node labels {node_id: int}.
        num_classes (int): Number of output classes.
        hidden_channels (int): Hidden dimension size.
        epochs (int): Number of training epochs.
        lr (float): Learning rate.
        verbose (bool): Whether to print training progress.
        
    Returns:
        torch.nn.Module: Trained GraphSAGE model.
    """
    # Ensure consistent ordering of nodes
    sorted_nodes = sorted(attributes.keys())
    node_to_idx = {node: i for i, node in enumerate(sorted_nodes)}
    
    # Features
    x_data = [attributes[n] for n in sorted_nodes]
    x = torch.tensor(np.array(x_data), dtype=torch.float)
    
    # Labels
    y_data = [cluster_labels[n] for n in sorted_nodes]
    y = torch.tensor(y_data, dtype=torch.long)
    
    # Edges
    # Convert NetworkX edges to PyG edge_index
    src = []
    dst = []
    for u, v in G.edges():
        if u in node_to_idx and v in node_to_idx:
            src.append(node_to_idx[u])
            dst.append(node_to_idx[v])
            # Add reverse edges for undirected graph
            src.append(node_to_idx[v])
            dst.append(node_to_idx[u])
            
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    
    # Create Data object
    data = Data(x=x, edge_index=edge_index, y=y)
    
    # Initialize model and device
    device = get_optimal_device()
    
    # Optimize CPU threads if using CPU
    if device.type == 'cpu':
        num_threads = os.cpu_count()
        if num_threads:
            torch.set_num_threads(num_threads)
            
    model = GraphSAGE(in_channels=x.shape[1], 
                      hidden_channels=hidden_channels, 
                      out_channels=num_classes).to(device)
    data = data.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    
    initial_loss = None
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.nll_loss(out, data.y)
        
        # Sanity check: NaN loss
        if torch.isnan(loss):
            if verbose:
                print(f"Epoch {epoch}: Loss is NaN. Stopping training.")
            break
            
        loss.backward()
        optimizer.step()
        
        current_loss = loss.item()
        if initial_loss is None:
            initial_loss = current_loss
            
        # Sanity check: Divergence (loss exploded to > 5x initial loss)
        if current_loss > 5 * initial_loss:
            if verbose:
                print(f"Epoch {epoch}: Loss diverging ({current_loss:.4f} > 5 * {initial_loss:.4f}). Stopping.")
            break
            
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"Epoch {epoch:03d}/{epochs}: Loss {current_loss:.4f}")

        
    return model

def train_reddit_model(model, loader, epochs=5, lr=0.01, num_batches=None):
    """
    Trains the GraphSAGE model on Reddit using NeighborLoader.
    
    Args:
        model: GraphSAGE model to train.
        loader: NeighborLoader for mini-batch training.
        epochs: Number of training epochs.
        lr: Learning rate.
        num_batches: Total number of batches (for progress bar). If None, uses len(loader).
    """
    device = get_optimal_device()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    model.train()
    
    # Try to get total batches for progress bar
    try:
        total_batches = num_batches if num_batches else len(loader)
    except:
        total_batches = None
    
    print(f"\n--- Starting Training on Reddit (Device: {device}) ---")
    print(f"    Batches per epoch: {total_batches if total_batches else 'unknown'}")
    
    for epoch in range(epochs):
        total_loss = 0
        total_nodes = 0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}", total=total_batches)
        for batch in pbar:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # Forward pass
            # batch.x is features of all nodes in the batch (target + neighbors)
            # batch.edge_index is edges in the subgraph
            out = model(batch.x, batch.edge_index)
            
            # We only compute loss on the target nodes (batch_size)
            # In NeighborLoader, the first batch_size nodes are the target nodes
            batch_size = batch.batch_size
            out = out[:batch_size]
            y = batch.y[:batch_size]
            
            loss = F.nll_loss(out, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * batch_size
            total_nodes += batch_size
            
            pbar.set_postfix({"loss": f"{total_loss / total_nodes:.4f}"})
            
            # Memory optimization: clear cache periodically
            if device.type == 'cuda' and total_nodes % 10000 == 0:
                torch.cuda.empty_cache()
            elif device.type == 'mps' and total_nodes % 10000 == 0:
                # MPS doesn't have empty_cache, but we can delete intermediate tensors
                del out, loss
                
        # End of epoch memory cleanup
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            
        avg_loss = total_loss / total_nodes if total_nodes > 0 else 0
        print(f"    Epoch {epoch+1} complete. Avg Loss: {avg_loss:.4f}")
            
    print("--- Training Complete ---\n")
    return model
