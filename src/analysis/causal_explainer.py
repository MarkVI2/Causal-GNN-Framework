import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.utils import degree, to_undirected
import numpy as np
import copy
import warnings
import gc

class CausalGraphExplainer:
    """
    A Causal Inference Explainer for Graph Neural Networks.
    
    This class implements causal attribution methods based on "Neural Network Attributions: A Causal Perspective".
    It performs topological interventions (edge removals, attribute perturbations) to calculate 
    Average Causal Effect (ACE) scores.
    
    Memory Optimization Notes:
    - Uses edge masking instead of graph cloning where possible
    - Supports chunked processing for large neighbor sets
    - Clears intermediate tensors aggressively
    
    Attributes:
        model (torch.nn.Module): The trained GNN model.
        device (torch.device): The device to run computations on (cuda, mps, or cpu).
    """
    
    def __init__(self, model, device=None):
        """
        Initialize the CausalGraphExplainer.
        
        Args:
            model (torch.nn.Module): The trained GraphSAGE model.
            device (str or torch.device, optional): Device to use. If None, automatically detects best available.
        """
        self.model = model
        
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
            
        self.model.to(self.device)
        self.model.eval()
    
    def _compute_ace_single_edge_efficient(self, data, target_node_idx, edge_to_remove, pred_class, conf_orig):
        """
        Compute ACE for removing a single edge WITHOUT cloning the entire graph.
        Uses in-place edge masking which is more memory efficient.
        
        Args:
            data: Original graph data
            target_node_idx: Target node index
            edge_to_remove: Tuple (u, v) of edge to remove
            pred_class: Originally predicted class
            conf_orig: Original confidence
            
        Returns:
            float: ACE score for this edge
        """
        u, v = edge_to_remove
        edge_index = data.edge_index.to(self.device)
        
        # Create mask for edges to keep (all except u-v and v-u)
        mask = ~(((edge_index[0] == u) & (edge_index[1] == v)) | 
                 ((edge_index[0] == v) & (edge_index[1] == u)))
        
        perturbed_edge_index = edge_index[:, mask]
        
        with torch.no_grad():
            out = self.model(data.x.to(self.device), perturbed_edge_index)
            probs = torch.exp(out)
            conf_perturbed = probs[target_node_idx, pred_class].item()
        
        return conf_orig - conf_perturbed
        
    def _get_prediction(self, batch):
        """
        Run inference on a batch of graphs.
        
        Args:
            batch (torch_geometric.data.Batch): Batch of graph data.
            
        Returns:
            torch.Tensor: Probabilities (exp of log_softmax) for the target nodes.
                          Shape: (batch_size, num_classes)
        """
        assert not self.model.training, "Model must be in eval() mode for explanation!"
        
        batch = batch.to(self.device)
        
        with torch.no_grad():
            # Assuming the model returns log_softmax
            out = self.model(batch.x, batch.edge_index)
            probs = torch.exp(out)
            
        # We need to extract the predictions for the target nodes in each graph of the batch.
        # If the batch is formed by disjoint graphs, we need to know which node is the target in each graph.
        # However, usually we batch subgraphs where the target node is at a specific position or we can track it.
        # For simplicity, if we are passing a batch of full graphs (clones), the target node index 
        # needs to be adjusted for the batch.
        # But wait, if we use Batch.from_data_list, it shifts indices.
        # We need to know the index of the target node in the batched x.
        
        return probs

    def _create_perturbed_batch(self, original_data, perturbations, target_node_idx, max_batch_size=8):
        """
        Creates a batch of perturbed graphs with MEMORY OPTIMIZATION.
        
        Instead of cloning entire graphs, we use a shared node feature tensor
        and only create new edge_index tensors (which are much smaller).
        
        Args:
            original_data (Data): The original graph data.
            perturbations (list of dict): List of perturbations to apply. 
            target_node_idx (int): The index of the target node in the original data.
            max_batch_size (int): Maximum graphs per batch to limit memory.
            
        Returns:
            Batch: A PyG Batch object containing all perturbed graphs.
            list[int]: List of target node indices in the batched graph.
        """
        data_list = []
        
        # Ensure original_data tensors are on correct device
        original_edge_index = original_data.edge_index.to(self.device)
        original_x = original_data.x.to(self.device)
        
        for pert in perturbations:
            # OPTIMIZATION: Only clone edge_index, share x tensor when possible
            if 'attr_perturbation' not in pert:
                # No attribute change - create minimal Data with shared x reference
                new_edge_index = original_edge_index
                
                if 'edges_to_remove' in pert:
                    edges_to_remove = pert['edges_to_remove']
                    mask = torch.ones(original_edge_index.size(1), dtype=torch.bool, device=self.device)
                    
                    for u, v in edges_to_remove:
                        idx_1 = (original_edge_index[0] == u) & (original_edge_index[1] == v)
                        idx_2 = (original_edge_index[0] == v) & (original_edge_index[1] == u)
                        mask = mask & (~idx_1) & (~idx_2)
                    
                    new_edge_index = original_edge_index[:, mask]
                
                # Create Data with SHARED x (no clone)
                data = Data(
                    x=original_x,  # Shared reference - no memory copy!
                    edge_index=new_edge_index,
                    num_nodes=original_data.num_nodes
                )
            else:
                # Must clone x for attribute perturbation
                data = Data(
                    x=original_x.clone(),
                    edge_index=original_edge_index.clone(),
                    num_nodes=original_data.num_nodes
                )
                ap = pert['attr_perturbation']
                data.x[ap['node_idx']] = ap['value']
                
                if 'edges_to_remove' in pert:
                    edges_to_remove = pert['edges_to_remove']
                    mask = torch.ones(data.edge_index.size(1), dtype=torch.bool, device=data.edge_index.device)
                    for u, v in edges_to_remove:
                        idx_1 = (data.edge_index[0] == u) & (data.edge_index[1] == v)
                        idx_2 = (data.edge_index[0] == v) & (data.edge_index[1] == u)
                        mask = mask & (~idx_1) & (~idx_2)
                    data.edge_index = data.edge_index[:, mask]
            
            data_list.append(data)
        
        # Create batch and ensure it's on the correct device
        batch = Batch.from_data_list(data_list)
        batch = batch.to(self.device)
        
        num_nodes = original_data.num_nodes
        batched_target_indices = [i * num_nodes + target_node_idx for i in range(len(data_list))]
        
        # Clean up intermediate list
        del data_list
        
        return batch, batched_target_indices

    def explain_homophily(self, data, target_node_idx, max_neighbors=20, chunk_size=8):
        """
        Calculate ACE for each neighbor to identify Homophily.
        
        MEMORY OPTIMIZATIONS:
        - Limits analysis to top max_neighbors by degree (most likely influential)
        - Processes in chunks to avoid OOM
        - Uses efficient single-edge ACE when chunk_size=1
        
        Args:
            data (Data): The graph data containing the newcomer.
            target_node_idx (int): The index of the newcomer node.
            max_neighbors (int): Max neighbors to analyze (sorted by degree).
            chunk_size (int): Process this many perturbations at once.
            
        Returns:
            dict: Results containing 'edge_ace', 'hub_analysis', and 'dominant_factor'.
        """
        # 1. Get original prediction
        self.model.eval()
        data_x = data.x.to(self.device)
        data_edge_index = data.edge_index.to(self.device)
        
        with torch.no_grad():
            out_orig = self.model(data_x, data_edge_index)
            probs_orig = torch.exp(out_orig)
            target_prob_orig = probs_orig[target_node_idx]
            pred_class = int(target_prob_orig.argmax().item())
            conf_orig = target_prob_orig[pred_class].item()

        # 2. Identify neighbors
        edge_index = data.edge_index.to(self.device)
        neighbors = edge_index[1][edge_index[0] == target_node_idx].tolist()
        neighbors = list(set(neighbors))
        
        if not neighbors:
            return {
                "status": "No neighbors found",
                "predicted_class": pred_class,
                "original_confidence": conf_orig,
                "ace_scores": {},
                "hub_analysis": [],
                "driven_by_homophily": False,
                "most_influential_neighbor": None
            }

        # OPTIMIZATION: Limit to top neighbors by degree (most likely to be influential)
        if len(neighbors) > max_neighbors:
            d = degree(edge_index[0], num_nodes=data.num_nodes)
            neighbor_degrees = [(n, d[n].item()) for n in neighbors]
            neighbor_degrees.sort(key=lambda x: -x[1])  # Sort by degree descending
            neighbors = [n for n, _ in neighbor_degrees[:max_neighbors]]

        # Calculate degrees for hub analysis
        d = degree(edge_index[0], num_nodes=data.num_nodes)
        mean_deg = d.mean().item()
        std_deg = d.std().item() if d.std().item() > 0 else 1.0
        hub_threshold = mean_deg + std_deg

        ace_scores = {}
        hub_analysis = []
        max_ace = -1.0
        most_influential_neighbor = None

        # 3. CHUNKED PROCESSING - process neighbors in small batches
        for chunk_start in range(0, len(neighbors), chunk_size):
            chunk_neighbors = neighbors[chunk_start:chunk_start + chunk_size]
            
            if chunk_size == 1 or len(chunk_neighbors) == 1:
                # Use efficient single-edge method
                for neighbor in chunk_neighbors:
                    ace = self._compute_ace_single_edge_efficient(
                        data, target_node_idx, (target_node_idx, neighbor), 
                        pred_class, conf_orig
                    )
                    ace_scores[neighbor] = ace
                    
                    is_hub = d[neighbor].item() > hub_threshold
                    
                    # Quick label flip check
                    edge_index_temp = data.edge_index.to(self.device)
                    mask = ~(((edge_index_temp[0] == target_node_idx) & (edge_index_temp[1] == neighbor)) |
                             ((edge_index_temp[0] == neighbor) & (edge_index_temp[1] == target_node_idx)))
                    with torch.no_grad():
                        out_pert = self.model(data_x, edge_index_temp[:, mask])
                        pred_perturbed = torch.exp(out_pert)[target_node_idx].argmax().item()
                    label_flip = pred_perturbed != pred_class
                    
                    hub_analysis.append({
                        'neighbor': neighbor, 'ace': ace, 'is_hub': is_hub,
                        'label_flip': label_flip, 'degree': d[neighbor].item()
                    })
                    
                    if ace > max_ace:
                        max_ace = ace
                        most_influential_neighbor = neighbor
            else:
                # Batched processing for this chunk
                perturbations = [{'edges_to_remove': [(target_node_idx, n)]} for n in chunk_neighbors]
                batch, batched_indices = self._create_perturbed_batch(data, perturbations, target_node_idx)
                
                all_probs = self._get_prediction(batch)
                target_probs = all_probs[batched_indices]
                
                for i, neighbor in enumerate(chunk_neighbors):
                    prob_perturbed = target_probs[i]
                    conf_perturbed = prob_perturbed[pred_class].item()
                    ace = conf_orig - conf_perturbed
                    ace_scores[neighbor] = ace
                    
                    is_hub = d[neighbor].item() > hub_threshold
                    pred_perturbed = prob_perturbed.argmax().item()
                    label_flip = pred_perturbed != pred_class
                    
                    hub_analysis.append({
                        'neighbor': neighbor, 'ace': ace, 'is_hub': is_hub,
                        'label_flip': label_flip, 'degree': d[neighbor].item()
                    })
                    
                    if ace > max_ace:
                        max_ace = ace
                        most_influential_neighbor = neighbor
                
                # Memory cleanup after each chunk
                del batch, all_probs, target_probs, perturbations
                gc.collect()

        # Determine if driven by homophily (high ACE from a Hub)
        driven_by_homophily = False
        for item in hub_analysis:
            if item['is_hub'] and item['label_flip']:
                driven_by_homophily = True
                break
                
        return {
            'predicted_class': pred_class,
            'original_confidence': conf_orig,
            'ace_scores': ace_scores,
            'hub_analysis': hub_analysis,
            'driven_by_homophily': driven_by_homophily,
            'most_influential_neighbor': most_influential_neighbor
        }

    def explain_triadic_closure(self, data, target_node_idx, max_triangles=10):
        """
        Calculate ACE for removing pairs of edges forming triangles.
        
        Args:
            data (Data): The graph data.
            target_node_idx (int): The newcomer node index.
            
        Returns:
            dict: Analysis of triadic closure influence.
        """
        # 1. Get original prediction (reuse or recompute)
        # For simplicity, recompute or assume passed. I'll recompute to be safe/stateless.
        with torch.no_grad():
            out_orig = self.model(data.x.to(self.device), data.edge_index.to(self.device))
            probs_orig = torch.exp(out_orig)
            target_prob_orig = probs_orig[target_node_idx]
            pred_class = int(target_prob_orig.argmax().item())
            conf_orig = target_prob_orig[pred_class].item()

        # 2. Find triangles
        edge_index = data.edge_index
        neighbors = edge_index[1][edge_index[0] == target_node_idx].tolist()
        neighbors = list(set(neighbors))
        
        triangles = []
        # Check pairs of neighbors
        neighbor_set = set(neighbors)
        
        # Build adjacency for fast lookup
        # Or just iterate edges
        adj = {u: set() for u in neighbors}
        # We only care about connections between neighbors
        # Filter edges where both ends are in neighbors
        mask = torch.isin(edge_index[0], torch.tensor(neighbors).to(edge_index.device)) & \
               torch.isin(edge_index[1], torch.tensor(neighbors).to(edge_index.device))
        sub_edges = edge_index[:, mask]
        
        for i in range(sub_edges.size(1)):
            u, v = sub_edges[0, i].item(), sub_edges[1, i].item()
            if u in adj: adj[u].add(v)
            if v in adj: adj[v].add(u)
            
        # Identify unique triangles (u, v1, v2)
        seen_pairs = set()
        for v1 in neighbors:
            for v2 in adj[v1]:
                if v2 in neighbor_set and v1 < v2: # Avoid duplicates
                    triangles.append((v1, v2))

        if not triangles:
            return {
                "status": "No triangles found",
                "driven_by_triadic_closure": False,
                "triangle_details": []
            }

        # 3. Prepare perturbations
        # We need:
        # a) ACE for removing (u, v1)
        # b) ACE for removing (u, v2)
        # c) ACE for removing BOTH
        
        perturbations = []
        for v1, v2 in triangles:
            # Remove both
            perturbations.append({'edges_to_remove': [(target_node_idx, v1), (target_node_idx, v2)]})
            
        # 4. Batched Inference
        batch, batched_indices = self._create_perturbed_batch(data, perturbations, target_node_idx)
        all_probs = self._get_prediction(batch)
        target_probs = all_probs[batched_indices]
        
        results = []
        driven_by_triadic = False
        
        # We also need single edge ACEs. 
        # We can call explain_homophily to get them, or re-run here.
        # Calling explain_homophily is cleaner but might be redundant computation.
        # Let's assume we run explain_homophily separately or just re-run single edge removals here if needed.
        # For efficiency, let's just add single edge removals to the batch?
        # But mapping them back is complex.
        # Let's just run explain_homophily first inside this method? No, that's circular or nested.
        # I'll just do a quick single-edge check for the triangle nodes.
        
        # Let's add single edge perturbations to the batch as well to be efficient!
        # But wait, `explain_homophily` might have already been called.
        # I'll assume the user calls this method specifically for triadic analysis.
        
        # Refined plan:
        # Batch contains: [Remove(v1, v2) for all triangles]
        # We also need [Remove(v1), Remove(v2)] for comparison.
        # Let's add them to the batch.
        
        # Re-build perturbations list
        perturbations = []
        triangle_map = [] # Stores (v1, v2, idx_both, idx_v1, idx_v2)
        
        # We need a map of single edge perturbations to reuse them
        single_edge_map = {} # neighbor -> batch_idx
        
        current_batch_idx = 0
        
        # First, add all single edge removals for neighbors involved in triangles
        involved_neighbors = set()
        for v1, v2 in triangles:
            involved_neighbors.add(v1)
            involved_neighbors.add(v2)
            
        for v in involved_neighbors:
            perturbations.append({'edges_to_remove': [(target_node_idx, v)]})
            single_edge_map[v] = current_batch_idx
            current_batch_idx += 1
            
        # Then add double edge removals
        for v1, v2 in triangles:
            perturbations.append({'edges_to_remove': [(target_node_idx, v1), (target_node_idx, v2)]})
            idx_both = current_batch_idx
            current_batch_idx += 1
            
            triangle_map.append({
                'v1': v1,
                'v2': v2,
                'idx_both': idx_both,
                'idx_v1': single_edge_map[v1],
                'idx_v2': single_edge_map[v2]
            })
            
        batch, batched_indices = self._create_perturbed_batch(data, perturbations, target_node_idx)
        all_probs = self._get_prediction(batch)
        target_probs = all_probs[batched_indices]
        
        for item in triangle_map:
            prob_v1 = target_probs[item['idx_v1']]
            prob_v2 = target_probs[item['idx_v2']]
            prob_both = target_probs[item['idx_both']]
            
            ace_v1 = conf_orig - prob_v1[pred_class].item()
            ace_v2 = conf_orig - prob_v2[pred_class].item()
            ace_both = conf_orig - prob_both[pred_class].item()
            
            # Logic: If single edge removal has Low ACE, but pair removal has High ACE
            # We define "Low" and "High" relative to each other.
            # e.g. ACE_both > ACE_v1 + ACE_v2 (Synergy)
            # Or simply ACE_both significantly larger than max(ACE_v1, ACE_v2)
            
            synergy = ace_both - max(ace_v1, ace_v2)
            
            is_triadic = False
            if ace_v1 < 0.1 and ace_v2 < 0.1 and ace_both > 0.2: # Heuristic thresholds
                 is_triadic = True
                 driven_by_triadic = True
            
            results.append({
                'triangle': (item['v1'], item['v2']),
                'ace_v1': ace_v1,
                'ace_v2': ace_v2,
                'ace_both': ace_both,
                'synergy': synergy,
                'is_triadic': is_triadic
            })
            
        return {
            'driven_by_triadic_closure': driven_by_triadic,
            'triangle_details': results
        }

    def compare_structure_vs_attributes(self, data, target_node_idx):
        """
        Compare the influence of Structure vs Attributes.
        
        Args:
            data (Data): The graph data.
            target_node_idx (int): The newcomer node index.
            
        Returns:
            dict: Comparison results.
        """
        # 1. Original
        with torch.no_grad():
            out_orig = self.model(data.x.to(self.device), data.edge_index.to(self.device))
            probs_orig = torch.exp(out_orig)
            target_prob_orig = probs_orig[target_node_idx]
            pred_class = int(target_prob_orig.argmax().item())
            conf_orig = target_prob_orig[pred_class].item()
            
        # 2. Perturbations
        perturbations = []
        
        # a) Structure: Remove ALL edges connected to target
        edge_index = data.edge_index.to(self.device)
        neighbors = edge_index[1][edge_index[0] == target_node_idx].tolist()
        edges_to_remove = [(target_node_idx, n) for n in neighbors]
        perturbations.append({'edges_to_remove': edges_to_remove})
        
        # b) Attributes: Replace with global mean (or noise)
        # Calculate global mean of attributes
        global_mean = data.x.to(self.device).mean(dim=0)
        perturbations.append({'attr_perturbation': {'node_idx': target_node_idx, 'value': global_mean}})
        
        # 3. Batch
        batch, batched_indices = self._create_perturbed_batch(data, perturbations, target_node_idx)
        all_probs = self._get_prediction(batch)
        target_probs = all_probs[batched_indices]
        
        # 4. Calculate ACE
        prob_struct = target_probs[0]
        prob_attr = target_probs[1]
        
        ace_struct = conf_orig - prob_struct[pred_class].item()
        ace_attr = conf_orig - prob_attr[pred_class].item()
        
        ratio = ace_struct / (ace_attr + 1e-6)
        
        dominant = "Structure" if ace_struct > ace_attr else "Attributes"
        if abs(ace_struct - ace_attr) < 0.05:
            dominant = "Balanced"
            
        return {
            'ace_structure': ace_struct,
            'ace_attributes': ace_attr,
            'ratio_struct_attr': ratio,
            'dominant_signal': dominant
        }
        
    def compute_fidelity(self, data, target_node_idx, top_k=3):
        """
        Compute Fidelity- and Fidelity+ metrics for explanation faithfulness.
        
        Fidelity- (Fid_-): Drop in confidence when top-k causal edges are REMOVED.
        Fidelity+ (Fid_+): Confidence when ONLY top-k causal edges are KEPT.
        
        Args:
            data (Data): The graph data.
            target_node_idx (int): The newcomer node index.
            top_k (int): Number of top causal edges to consider.
            
        Returns:
            dict: Dictionary containing 'fidelity_minus', 'fidelity_plus', 
                  'original_confidence', 'top_k_edges', and 'predicted_class'.
        """
        # 1. Get original prediction and ACE scores
        homophily_results = self.explain_homophily(data, target_node_idx)
        ace_scores = homophily_results['ace_scores']
        pred_class = homophily_results['predicted_class']
        conf_orig = homophily_results['original_confidence']
        
        if not ace_scores:
            return {
                'fidelity_minus': 0.0,
                'fidelity_plus': conf_orig,
                'original_confidence': conf_orig,
                'top_k_edges': [],
                'predicted_class': pred_class,
                'status': 'No edges to analyze'
            }
        
        # 2. Sort edges by ACE and get top-k
        sorted_edges = sorted(ace_scores.items(), key=lambda x: -x[1])
        top_k_neighbors = [n for n, _ in sorted_edges[:top_k]]
        top_k_edges = [(target_node_idx, n) for n in top_k_neighbors]
        
        # 3. Compute Fidelity- (remove top-k edges)
        edges_to_remove_minus = top_k_edges
        perturbations = [{'edges_to_remove': edges_to_remove_minus}]
        
        # 4. Compute Fidelity+ (keep ONLY top-k edges, remove all others)
        edge_index = data.edge_index
        all_neighbors = edge_index[1][edge_index[0] == target_node_idx].tolist()
        all_neighbors = list(set(all_neighbors))
        
        # Edges to remove for Fid+: all edges EXCEPT top-k
        edges_to_remove_plus = [(target_node_idx, n) for n in all_neighbors if n not in top_k_neighbors]
        if edges_to_remove_plus:
            perturbations.append({'edges_to_remove': edges_to_remove_plus})
        
        # 5. Batch inference
        batch, batched_indices = self._create_perturbed_batch(data, perturbations, target_node_idx)
        all_probs = self._get_prediction(batch)
        target_probs = all_probs[batched_indices]
        
        # 6. Calculate metrics
        prob_minus = target_probs[0]  # After removing top-k
        conf_minus = prob_minus[pred_class].item()
        fidelity_minus = conf_orig - conf_minus
        
        if len(perturbations) > 1:
            prob_plus = target_probs[1]  # After keeping only top-k
            fidelity_plus = prob_plus[pred_class].item()
        else:
            # All edges are in top-k, so Fid+ = original confidence
            fidelity_plus = conf_orig
        
        return {
            'fidelity_minus': fidelity_minus,
            'fidelity_plus': fidelity_plus,
            'original_confidence': conf_orig,
            'top_k_edges': top_k_edges,
            'predicted_class': pred_class,
            'confidence_after_removal': conf_minus,
            'num_edges_analyzed': len(all_neighbors)
        }
        
    def check_model_stability(self, data, target_node_idx, num_samples=5):
        """
        Sanity check: Ensure model is not outputting static predictions (Model Collapse).
        Runs the model multiple times (if there's stochasticity like Dropout) or checks variance across batch.
        Since we are in eval() mode, Dropout is off. 
        So we check if the model is sensitive to small noise.
        """
        # Add small noise to attributes
        perturbations = []
        for _ in range(num_samples):
            noise = torch.randn_like(data.x[target_node_idx]) * 0.01
            perturbations.append({'attr_perturbation': {'node_idx': target_node_idx, 'value': data.x[target_node_idx] + noise}})
            
        batch, batched_indices = self._create_perturbed_batch(data, perturbations, target_node_idx)
        all_probs = self._get_prediction(batch)
        target_probs = all_probs[batched_indices]
        
        # Check variance of predictions
        # If variance is 0, it's stable (deterministic). 
        # But if we want to check for "Collapse" (always predicting same class regardless of input), 
        # we need to look at the outputs.
        # Here we just check if it runs.
        
        # The prompt asked: "if prediction_variance < threshold: warn..."
        # This usually implies checking variance across *different inputs* or *dropout runs*.
        # Since we added noise, we expect some variance.
        
        variance = torch.var(target_probs, dim=0).mean().item()
        if variance < 1e-6:
            warnings.warn("Model is outputting static predictions (Model Collapse Risk)")
            
        return variance

