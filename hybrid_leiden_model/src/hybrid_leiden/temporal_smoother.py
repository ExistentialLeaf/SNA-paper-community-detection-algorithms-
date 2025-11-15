"""
Temporal smoothing for community stability across snapshots.
"""
from typing import Dict, Any
import networkx as nx
import logging


class TemporalSmoother:
    """
    Applies temporal smoothing to maintain community stability across time.
    
    Preserves community assignments for nodes with high stability scores,
    balancing temporal consistency with current snapshot evidence.
    """
    
    def __init__(self):
        """Initialize temporal smoother."""
        self.logger = logging.getLogger(__name__)
    
    def apply_smoothing(self,
                       G: nx.Graph,
                       current_partition: Dict[Any, int],
                       prev_partition: Dict[Any, int],
                       smoothing_weight: float = 0.3,
                       stability_threshold: float = 0.7) -> Dict[Any, int]:
        """
        Apply temporal smoothing to current partition.
        
        For nodes with high stability (many neighbors with unchanged communities),
        preserve their previous community assignment if it doesn't significantly
        harm modularity.
        
        Args:
            G: NetworkX graph
            current_partition: Current snapshot partition
            prev_partition: Previous snapshot partition
            smoothing_weight: Weight for temporal consistency (0-1)
            stability_threshold: Stability score threshold for preservation
            
        Returns:
            Smoothed partition
        """
        if not prev_partition:
            self.logger.info("No previous partition - skipping temporal smoothing")
            return current_partition.copy()
        
        # Work with a copy
        smoothed_partition = current_partition.copy()
        
        # Track smoothing statistics
        nodes_smoothed = 0
        nodes_evaluated = 0
        
        # Evaluate each node
        for node in G.nodes():
            if node not in prev_partition or node not in current_partition:
                # New or removed node - keep current assignment
                continue
            
            nodes_evaluated += 1
            
            # Check if assignment changed
            if current_partition[node] == prev_partition[node]:
                # No change - already stable
                continue
            
            # Calculate stability score
            stability = self._calculate_stability_score(G, node, prev_partition, current_partition)
            
            # If high stability, consider preserving previous assignment
            if stability >= stability_threshold:
                # Check modularity impact
                from ..eval.metrics import calculate_modularity
                
                # Calculate modularity with current assignment
                current_Q = calculate_modularity(G, smoothed_partition)
                
                # Temporarily change to previous assignment
                old_assignment = smoothed_partition[node]
                smoothed_partition[node] = prev_partition[node]
                
                # Calculate modularity with previous assignment
                prev_Q = calculate_modularity(G, smoothed_partition)
                
                # Accept if modularity decrease is small (< 0.01)
                if prev_Q >= current_Q - 0.01:
                    # Keep previous assignment
                    nodes_smoothed += 1
                else:
                    # Revert to current assignment
                    smoothed_partition[node] = old_assignment
        
        # Log statistics
        if nodes_evaluated > 0:
            smoothed_pct = nodes_smoothed / nodes_evaluated * 100
            self.logger.info(
                f"Temporal smoothing: {nodes_smoothed}/{nodes_evaluated} nodes "
                f"({smoothed_pct:.1f}%) preserved from previous snapshot"
            )
        
        return smoothed_partition
    
    def _calculate_stability_score(self,
                                  G: nx.Graph,
                                  node: Any,
                                  prev_partition: Dict[Any, int],
                                  current_partition: Dict[Any, int]) -> float:
        """
        Calculate stability score for a node.
        
        Stability = fraction of neighbors with unchanged community assignments
        
        Args:
            G: NetworkX graph
            node: Node to evaluate
            prev_partition: Previous partition
            current_partition: Current partition
            
        Returns:
            Stability score in range [0.0, 1.0]
        """
        neighbors = list(G.neighbors(node))
        
        if not neighbors:
            # Isolated node - zero stability
            return 0.0
        
        # Count neighbors with stable assignments
        stable_neighbors = 0
        total_neighbors = 0
        
        for neighbor in neighbors:
            if neighbor in prev_partition and neighbor in current_partition:
                total_neighbors += 1
                if prev_partition[neighbor] == current_partition[neighbor]:
                    stable_neighbors += 1
        
        if total_neighbors == 0:
            return 0.0
        
        stability = stable_neighbors / total_neighbors
        return stability
    
    def calculate_temporal_stability_metrics(self,
                                            current_partition: Dict[Any, int],
                                            prev_partition: Dict[Any, int]) -> Dict[str, float]:
        """
        Calculate temporal stability metrics between partitions.
        
        Args:
            current_partition: Current partition
            prev_partition: Previous partition
            
        Returns:
            Dictionary with stability metrics (ARI, node_agreement, etc.)
        """
        if not prev_partition or not current_partition:
            return {
                'ari': 0.0,
                'node_agreement': 0.0,
                'common_nodes': 0
            }
        
        from ..eval.metrics import calculate_ari
        
        # Calculate Adjusted Rand Index
        ari = calculate_ari(prev_partition, current_partition)
        
        # Calculate simple node agreement
        common_nodes = set(prev_partition.keys()) & set(current_partition.keys())
        if common_nodes:
            agreements = sum(1 for n in common_nodes 
                           if prev_partition[n] == current_partition[n])
            node_agreement = agreements / len(common_nodes)
        else:
            node_agreement = 0.0
        
        return {
            'ari': ari,
            'node_agreement': node_agreement,
            'common_nodes': len(common_nodes)
        }
