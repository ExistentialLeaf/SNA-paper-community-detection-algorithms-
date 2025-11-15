"""
Embedding-based refinement engine for boundary nodes.
"""
from typing import Dict, Set, Tuple, Any, List
from collections import defaultdict
import networkx as nx
import numpy as np
from scipy.spatial.distance import cosine
import logging


class EmbeddingRefinementEngine:
    """
    Refines community assignments for boundary nodes using embedding similarity.
    
    The engine iteratively evaluates alternative community assignments for boundary
    nodes based on embedding similarity to community centroids, accepting moves
    only when they improve modularity.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize refinement engine.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.logger = logging.getLogger(__name__)
        np.random.seed(random_state)
    
    def refine_partition(self,
                        G: nx.Graph,
                        initial_partition: Dict[Any, int],
                        embeddings: Dict[str, List[float]],
                        boundary_nodes: Set[Any],
                        max_iterations: int = 3,
                        similarity_weight: float = 0.5) -> Tuple[Dict[Any, int], Dict[str, Any]]:
        """
        Refine partition by reassigning boundary nodes based on embedding similarity.
        
        Args:
            G: NetworkX graph
            initial_partition: Initial community partition
            embeddings: Node embeddings (node_id -> embedding vector)
            boundary_nodes: Set of boundary nodes to refine
            max_iterations: Maximum refinement iterations
            similarity_weight: Weight for embedding similarity (vs structural evidence)
            
        Returns:
            Tuple of (refined_partition, refinement_metrics)
        """
        if not boundary_nodes or not embeddings:
            self.logger.info("No boundary nodes or embeddings - skipping refinement")
            return initial_partition.copy(), self._empty_metrics()
        
        # Work with a copy
        partition = initial_partition.copy()
        
        # Track metrics
        metrics = {
            'iterations': 0,
            'moves_per_iteration': [],
            'total_moves': 0,
            'modularity_improvement': 0.0
        }
        
        # Calculate initial modularity
        from ..eval.metrics import calculate_modularity
        initial_modularity = calculate_modularity(G, partition)
        
        self.logger.info(
            f"Starting refinement: {len(boundary_nodes)} boundary nodes, "
            f"initial Q={initial_modularity:.4f}"
        )
        
        # Iterative refinement
        for iteration in range(max_iterations):
            moves_made = self._refinement_iteration(
                G, partition, embeddings, boundary_nodes, similarity_weight
            )
            
            metrics['moves_per_iteration'].append(moves_made)
            metrics['total_moves'] += moves_made
            metrics['iterations'] = iteration + 1
            
            self.logger.info(f"Iteration {iteration + 1}: {moves_made} moves made")
            
            # Stop if converged (no moves)
            if moves_made == 0:
                self.logger.info("Converged - no moves made")
                break
        
        # Calculate final modularity
        final_modularity = calculate_modularity(G, partition)
        metrics['modularity_improvement'] = final_modularity - initial_modularity
        
        self.logger.info(
            f"Refinement complete: Q={final_modularity:.4f} "
            f"(+{metrics['modularity_improvement']:.4f}), "
            f"{metrics['total_moves']} total moves"
        )
        
        return partition, metrics
    
    def _refinement_iteration(self,
                             G: nx.Graph,
                             partition: Dict[Any, int],
                             embeddings: Dict[str, List[float]],
                             boundary_nodes: Set[Any],
                             similarity_weight: float) -> int:
        """
        Perform one iteration of refinement.
        
        Args:
            G: NetworkX graph
            partition: Current partition (modified in-place)
            embeddings: Node embeddings
            boundary_nodes: Boundary nodes to refine
            similarity_weight: Weight for embedding similarity
            
        Returns:
            Number of moves made
        """
        moves_made = 0
        
        # Calculate community centroids
        community_centroids = self._calculate_community_centroids(partition, embeddings)
        
        # Shuffle boundary nodes for randomness
        boundary_list = list(boundary_nodes)
        np.random.shuffle(boundary_list)
        
        # Try to refine each boundary node
        for node in boundary_list:
            if node not in partition:
                continue
            
            current_community = partition[node]
            node_str = str(node)
            
            if node_str not in embeddings:
                continue
            
            # Find best alternative community
            best_community, best_score = self._find_best_community(
                G, node, current_community, partition, 
                embeddings[node_str], community_centroids, similarity_weight
            )
            
            # Check if move improves modularity
            if best_community != current_community:
                delta_Q = self._calculate_modularity_delta(
                    G, partition, node, current_community, best_community
                )
                
                # Accept move if modularity improves
                if delta_Q > 0:
                    partition[node] = best_community
                    moves_made += 1
                    
                    # Update centroid for affected communities
                    self._update_centroid(community_centroids, current_community, 
                                        best_community, node_str, embeddings, partition)
        
        return moves_made
    
    def _calculate_community_centroids(self,
                                      partition: Dict[Any, int],
                                      embeddings: Dict[str, List[float]]) -> Dict[int, np.ndarray]:
        """
        Calculate centroid (mean embedding) for each community.
        
        Args:
            partition: Community partition
            embeddings: Node embeddings
            
        Returns:
            Dictionary mapping community ID to centroid vector
        """
        community_embeddings = defaultdict(list)
        
        for node, community in partition.items():
            node_str = str(node)
            if node_str in embeddings:
                community_embeddings[community].append(embeddings[node_str])
        
        centroids = {}
        for community, emb_list in community_embeddings.items():
            if emb_list:
                centroids[community] = np.mean(emb_list, axis=0)
        
        return centroids
    
    def _find_best_community(self,
                            G: nx.Graph,
                            node: Any,
                            current_community: int,
                            partition: Dict[Any, int],
                            node_embedding: List[float],
                            community_centroids: Dict[int, np.ndarray],
                            similarity_weight: float) -> Tuple[int, float]:
        """
        Find the best community for a node based on embedding similarity and structure.
        
        Args:
            G: NetworkX graph
            node: Node to evaluate
            current_community: Current community of node
            partition: Current partition
            node_embedding: Embedding vector for node
            community_centroids: Community centroid embeddings
            similarity_weight: Weight for embedding similarity
            
        Returns:
            Tuple of (best_community_id, best_score)
        """
        node_emb = np.array(node_embedding)
        
        # Get neighbor communities (structural evidence)
        neighbor_communities = defaultdict(int)
        for neighbor in G.neighbors(node):
            if neighbor in partition:
                neighbor_communities[partition[neighbor]] += 1
        
        # Evaluate each community
        best_community = current_community
        best_score = -float('inf')
        
        for community, centroid in community_centroids.items():
            # Calculate embedding similarity
            try:
                similarity = 1 - cosine(node_emb, centroid)
            except:
                similarity = 0.0
            
            # Calculate structural score (fraction of neighbors in this community)
            total_neighbors = sum(neighbor_communities.values())
            structural_score = neighbor_communities.get(community, 0) / max(1, total_neighbors)
            
            # Combined score
            score = similarity_weight * similarity + (1 - similarity_weight) * structural_score
            
            if score > best_score:
                best_score = score
                best_community = community
        
        return best_community, best_score
    
    def _calculate_modularity_delta(self,
                                   G: nx.Graph,
                                   partition: Dict[Any, int],
                                   node: Any,
                                   from_comm: int,
                                   to_comm: int) -> float:
        """
        Calculate change in modularity from moving node between communities.
        
        Uses fast incremental formula instead of full recalculation.
        Based on Louvain modularity gain formula.
        
        Args:
            G: NetworkX graph
            partition: Current partition
            node: Node to move
            from_comm: Source community
            to_comm: Target community
            
        Returns:
            Change in modularity (delta_Q)
        """
        if from_comm == to_comm:
            return 0.0
        
        # Total edge weight in graph
        m = G.size(weight='weight')
        if m == 0:
            return 0.0
        
        two_m = 2 * m
        
        # Node's degree (weighted)
        k_i = G.degree(node, weight='weight')
        
        # Edges from node to communities
        k_i_in_from = 0.0
        k_i_in_to = 0.0
        
        for neighbor in G.neighbors(node):
            if neighbor == node:
                continue
            
            edge_weight = G[node][neighbor].get('weight', 1.0)
            
            if neighbor in partition:
                if partition[neighbor] == from_comm:
                    k_i_in_from += edge_weight
                elif partition[neighbor] == to_comm:
                    k_i_in_to += edge_weight
        
        # Total degree of communities (sum of degrees of all nodes in community)
        sigma_from = sum(G.degree(n, weight='weight') 
                        for n in partition if partition[n] == from_comm)
        sigma_to = sum(G.degree(n, weight='weight') 
                      for n in partition if partition[n] == to_comm)
        
        # Modularity delta formula
        # delta_Q = (k_i_in_to - k_i_in_from) / m - k_i * (sigma_to - sigma_from + k_i) / (2m^2)
        delta_Q = ((k_i_in_to - k_i_in_from) / m - 
                  k_i * (sigma_to - sigma_from + k_i) / (two_m * two_m))
        
        return delta_Q
    
    def _update_centroid(self,
                        centroids: Dict[int, np.ndarray],
                        from_comm: int,
                        to_comm: int,
                        node_str: str,
                        embeddings: Dict[str, List[float]],
                        partition: Dict[Any, int]) -> None:
        """
        Update community centroids after a node move (for efficiency).
        
        Args:
            centroids: Community centroids dictionary (modified in-place)
            from_comm: Source community
            to_comm: Target community
            node_str: Node ID as string
            embeddings: Node embeddings
            partition: Current partition
        """
        # Recalculate affected centroids
        for community in [from_comm, to_comm]:
            comm_nodes = [n for n, c in partition.items() if c == community]
            comm_embeddings = [embeddings[str(n)] for n in comm_nodes 
                             if str(n) in embeddings]
            
            if comm_embeddings:
                centroids[community] = np.mean(comm_embeddings, axis=0)
            elif community in centroids:
                del centroids[community]
    
    def _empty_metrics(self) -> Dict[str, Any]:
        """Return empty metrics dictionary."""
        return {
            'iterations': 0,
            'moves_per_iteration': [],
            'total_moves': 0,
            'modularity_improvement': 0.0
        }
