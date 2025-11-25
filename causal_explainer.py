import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.utils import degree, to_undirected
import numpy as np
import copy
import warnings

class CausalGraphExplainer:
    """
    A Causal Inference Explainer for Graph Neural Networks.
    
    This class implements causal attribution methods based on "Neural Network Attributions: A Causal Perspective".
    It performs topological interventions (edge removals, attribute perturbations) to calculate 
    Average Causal Effect (ACE) scores.
    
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

    def _create_perturbed_batch(self, original_data, perturbations, target_node_idx):
        """
        Creates a batch of perturbed graphs.
        
        Args:
            original_data (Data): The original graph data.
            perturbations (list of dict): List of perturbations to apply. 
                                          Each dict can have 'edges_to_remove' (list of tuples) 
                                          and/or 'attr_perturbation' (dict with 'node_idx' and 'value').
            target_node_idx (int): The index of the target node in the original data.
            
        Returns:
            Batch: A PyG Batch object containing all perturbed graphs.
            list[int]: List of target node indices in the batched graph.
        """
        data_list = []
        target_indices = []
        
        # We need to be careful with deepcopying the whole graph if it's large.
        # But for "newcomer" scenarios, usually the graph is manageable or we work with subgraphs.
        # Assuming we can deepcopy.
        
        for pert in perturbations:
            # Shallow copy structure, deep copy tensors if we modify them
            # Actually, PyG Data objects are mutable. We should clone.
            data = original_data.clone()
            
            if 'edges_to_remove' in pert:
                edges_to_remove = pert['edges_to_remove'] # List of (u, v)
                
                # Remove edges. edge_index is (2, E)
                # We need to remove both (u, v) and (v, u) if undirected
                mask = torch.ones(data.edge_index.size(1), dtype=torch.bool, device=data.edge_index.device)
                
                for u, v in edges_to_remove:
                    # Find indices of edges (u, v) and (v, u)
                    # Note: edge_index contains global node indices
                    
                    # (u, v)
                    idx_1 = (data.edge_index[0] == u) & (data.edge_index[1] == v)
                    # (v, u)
                    idx_2 = (data.edge_index[0] == v) & (data.edge_index[1] == u)
                    
                    mask = mask & (~idx_1) & (~idx_2)
                
                data.edge_index = data.edge_index[:, mask]
                
            if 'attr_perturbation' in pert:
                # pert['attr_perturbation'] = {'node_idx': int, 'value': tensor}
                ap = pert['attr_perturbation']
                # Clone x to avoid modifying original
                data.x = data.x.clone()
                data.x[ap['node_idx']] = ap['value']
            
            data_list.append(data)
            
        # Create batch
        batch = Batch.from_data_list(data_list)
        
        # Calculate new target indices in the batch
        # In a Batch, nodes are concatenated. 
        # If original graph has N nodes, the target in i-th graph (0-indexed) is at:
        # i * N + target_node_idx (assuming all graphs have same number of nodes)
        # BUT, if we removed nodes, N changes. Here we only removed edges/changed attrs.
        # So N is constant.
        num_nodes = original_data.num_nodes
        batched_target_indices = [i * num_nodes + target_node_idx for i in range(len(data_list))]
        
        return batch, batched_target_indices

    def explain_homophily(self, data, target_node_idx):
        """
        Calculate ACE for each neighbor to identify Homophily.
        
        Args:
            data (Data): The graph data containing the newcomer.
            target_node_idx (int): The index of the newcomer node.
            
        Returns:
            dict: Results containing 'edge_ace', 'hub_analysis', and 'dominant_factor'.
        """
        # 1. Get original prediction
        self.model.eval()
        with torch.no_grad():
            out_orig = self.model(data.x.to(self.device), data.edge_index.to(self.device))
            probs_orig = torch.exp(out_orig)
            target_prob_orig = probs_orig[target_node_idx]
            pred_class = int(target_prob_orig.argmax().item())
            conf_orig = target_prob_orig[pred_class].item()

        # 2. Identify neighbors
        edge_index = data.edge_index
        # Find edges where source is target_node_idx
        neighbors = edge_index[1][edge_index[0] == target_node_idx].tolist()
        # Unique neighbors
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

        # 3. Prepare perturbations (remove one edge at a time)
        perturbations = []
        for neighbor in neighbors:
            perturbations.append({'edges_to_remove': [(target_node_idx, neighbor)]})
            
        # 4. Batched Inference
        batch, batched_indices = self._create_perturbed_batch(data, perturbations, target_node_idx)
        
        # Run model
        all_probs = self._get_prediction(batch)
        
        # Extract predictions for target nodes
        # all_probs is (batch_total_nodes, num_classes)
        target_probs = all_probs[batched_indices]
        
        # 5. Calculate ACE
        # ACE = Prob(original) - Prob(perturbed)
        # We look at the drop in confidence for the originally predicted class
        ace_scores = {}
        hub_analysis = []
        
        # Calculate degrees to identify hubs
        # We use the original graph's degrees
        d = degree(data.edge_index[0], num_nodes=data.num_nodes)
        # Simple hub definition: degree > mean + std
        mean_deg = d.mean().item()
        std_deg = d.std().item()
        hub_threshold = mean_deg + std_deg
        
        max_ace = -1.0
        most_influential_neighbor = None
        
        for i, neighbor in enumerate(neighbors):
            prob_perturbed = target_probs[i]
            conf_perturbed = prob_perturbed[pred_class].item()
            ace = conf_orig - conf_perturbed
            ace_scores[neighbor] = ace
            
            is_hub = d[neighbor].item() > hub_threshold
            
            # Check for label flip
            pred_perturbed = prob_perturbed.argmax().item()
            label_flip = pred_perturbed != pred_class
            
            hub_analysis.append({
                'neighbor': neighbor,
                'ace': ace,
                'is_hub': is_hub,
                'label_flip': label_flip,
                'degree': d[neighbor].item()
            })
            
            if ace > max_ace:
                max_ace = ace
                most_influential_neighbor = neighbor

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

    def explain_triadic_closure(self, data, target_node_idx):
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
        edge_index = data.edge_index
        neighbors = edge_index[1][edge_index[0] == target_node_idx].tolist()
        edges_to_remove = [(target_node_idx, n) for n in neighbors]
        perturbations.append({'edges_to_remove': edges_to_remove})
        
        # b) Attributes: Replace with global mean (or noise)
        # Calculate global mean of attributes
        global_mean = data.x.mean(dim=0)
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

