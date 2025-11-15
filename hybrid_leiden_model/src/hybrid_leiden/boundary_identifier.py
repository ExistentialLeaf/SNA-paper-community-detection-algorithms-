"""
Boundary node identification for focused refinement.
"""
from typing import Dict, Set, Tuple, Any
import networkx as nx
import logging


class BoundaryNodeIdentifier:
    """
    Identifies nodes with low community assignment confidence.
    
    Boundary nodes are those with significant connections to multiple communities,
    making them good candidates for refinement using embedding similarity.
    """
    
    def __init__(self):
        """Initialize boundary node identifier."""
        self.logger = logging.getLogger(__name__)
    
    def identify_boundary_nodes(self, 
                               G: nx.Graph, 
                               partition: Dict[Any, int],
                               confidence_threshold: float = 0.6) -> Tuple[Set[Any], Dict[Any, float]]:
        """
        Identify boundary nodes based on community assignment confidence.
        
        Confidence is calculated as the ratio of internal edges (to same community)
        to total edges for each node. Nodes with confidence below the threshold
        are considered boundary nodes.
        
        Args:
            G: NetworkX graph
            partition: Dictionary mapping node IDs to community IDs
            confidence_threshold: Threshold below which nodes are considered boundary nodes
            
        Returns:
            Tuple of (boundary_nodes_set, confidence_scores_dict)
        """
        if not partition or G.number_of_nodes() == 0:
            return set(), {}
        
        confidence_scores = {}
        boundary_nodes = set()
        
        for node in G.nodes():
            if node not in partition:
                # Node not in partition - treat as boundary with 0 confidence
                confidence_scores[node] = 0.0
                boundary_nodes.add(node)
                continue
            
            confidence = self._calculate_node_confidence(G, node, partition)
            confidence_scores[node] = confidence
            
            if confidence < confidence_threshold:
                boundary_nodes.add(node)
        
        # Log statistics
        total_nodes = len(confidence_scores)
        boundary_pct = len(boundary_nodes) / max(1, total_nodes) * 100
        
        self.logger.info(
            f"Identified {len(boundary_nodes)} boundary nodes "
            f"({boundary_pct:.1f}% of {total_nodes} total nodes) "
            f"with confidence < {confidence_threshold}"
        )
        
        return boundary_nodes, confidence_scores
    
    def _calculate_node_confidence(self, 
                                  G: nx.Graph, 
                                  node: Any, 
                                  partition: Dict[Any, int]) -> float:
        """
        Calculate community assignment confidence for a single node.
        
        Confidence = internal_edges / total_edges
        
        where:
        - internal_edges = edges to nodes in same community
        - total_edges = total degree of node
        
        Args:
            G: NetworkX graph
            node: Node ID
            partition: Dictionary mapping node IDs to community IDs
            
        Returns:
            Confidence score in range [0.0, 1.0]
        """
        # Get node's community
        node_community = partition[node]
        
        # Get neighbors
        neighbors = list(G.neighbors(node))
        
        if not neighbors:
            # Isolated node - zero confidence
            return 0.0
        
        # Count internal edges (to same community)
        internal_edges = 0
        total_edges = 0
        
        for neighbor in neighbors:
            if neighbor in partition:
                total_edges += 1
                if partition[neighbor] == node_community:
                    internal_edges += 1
        
        if total_edges == 0:
            # All neighbors not in partition - zero confidence
            return 0.0
        
        # Calculate confidence
        confidence = internal_edges / total_edges
        
        return confidence
    
    def get_confidence_statistics(self, confidence_scores: Dict[Any, float]) -> Dict[str, float]:
        """
        Calculate statistics about confidence score distribution.
        
        Args:
            confidence_scores: Dictionary mapping node IDs to confidence scores
            
        Returns:
            Dictionary with statistics (mean, std, min, max, median)
        """
        if not confidence_scores:
            return {
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'median': 0.0
            }
        
        import numpy as np
        
        scores = list(confidence_scores.values())
        
        return {
            'mean': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores)),
            'median': float(np.median(scores))
        }
