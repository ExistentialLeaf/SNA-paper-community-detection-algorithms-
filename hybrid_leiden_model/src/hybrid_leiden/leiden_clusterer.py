"""
Leiden clustering wrapper with fallback to Louvain.
"""
from typing import Dict, Any, Optional
import networkx as nx
import logging

# Try to import Leiden algorithm
try:
    import igraph as ig
    import leidenalg
    LEIDEN_AVAILABLE = True
except ImportError:
    LEIDEN_AVAILABLE = False
    ig = None
    leidenalg = None

# Fallback to Louvain
try:
    from community import community_louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False
    community_louvain = None


class LeidenClusterer:
    """
    Wrapper for Leiden algorithm with automatic fallback to Louvain.
    
    Leiden algorithm provides high-quality community detection with guaranteed
    modularity optimization. Falls back to Louvain if Leiden is unavailable.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize Leiden clusterer.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.logger = logging.getLogger(__name__)
        
        if not LEIDEN_AVAILABLE:
            self.logger.warning(
                "Leiden algorithm not available (leidenalg/igraph not installed). "
                "Falling back to Louvain algorithm."
            )
        
        if not LEIDEN_AVAILABLE and not LOUVAIN_AVAILABLE:
            raise RuntimeError(
                "Neither Leiden nor Louvain algorithm available. "
                "Install leidenalg+igraph or python-louvain."
            )
    
    def cluster(self, G: nx.Graph) -> Dict[Any, int]:
        """
        Apply Leiden algorithm to graph and return community partition.
        
        Args:
            G: NetworkX graph
            
        Returns:
            Dictionary mapping node IDs to community IDs
        """
        if G.number_of_nodes() == 0:
            return {}
        
        # Try Leiden first
        if LEIDEN_AVAILABLE:
            try:
                return self._cluster_leiden(G)
            except Exception as e:
                self.logger.warning(f"Leiden clustering failed: {e}. Falling back to Louvain.")
        
        # Fallback to Louvain
        if LOUVAIN_AVAILABLE:
            return self._cluster_louvain(G)
        
        # Should never reach here due to __init__ check
        raise RuntimeError("No clustering algorithm available")
    
    def _cluster_leiden(self, G: nx.Graph) -> Dict[Any, int]:
        """
        Apply Leiden algorithm using igraph.
        
        Args:
            G: NetworkX graph
            
        Returns:
            Dictionary mapping node IDs to community IDs
        """
        # Convert NetworkX graph to igraph
        # Create node ID mapping (NetworkX nodes can be any type, igraph needs integers)
        nodes = list(G.nodes())
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        
        # Create igraph graph
        g = ig.Graph(directed=False)
        g.add_vertices(len(nodes))
        
        # Add edges with weights
        edges = []
        weights = []
        for u, v, data in G.edges(data=True):
            edges.append((node_to_idx[u], node_to_idx[v]))
            weights.append(data.get('weight', 1.0))
        
        if edges:
            g.add_edges(edges)
            g.es['weight'] = weights
        
        # Run Leiden algorithm with modularity optimization
        if edges:
            partition = leidenalg.find_partition(
                g,
                leidenalg.ModularityVertexPartition,
                weights='weight',
                seed=self.random_state,
                n_iterations=-1  # Run until convergence
            )
        else:
            # No edges - each node is its own community
            partition = leidenalg.ModularityVertexPartition(g)
        
        # Convert back to NetworkX node IDs
        result = {}
        for idx, node in enumerate(nodes):
            result[node] = partition.membership[idx]
        
        return result
    
    def _cluster_louvain(self, G: nx.Graph) -> Dict[Any, int]:
        """
        Apply Louvain algorithm as fallback.
        
        Args:
            G: NetworkX graph
            
        Returns:
            Dictionary mapping node IDs to community IDs
        """
        if not LOUVAIN_AVAILABLE:
            raise RuntimeError("Louvain algorithm not available")
        
        # Louvain works directly with NetworkX graphs
        partition = community_louvain.best_partition(
            G, 
            weight='weight',
            random_state=self.random_state
        )
        
        return partition
    
    def calculate_modularity(self, G: nx.Graph, partition: Dict[Any, int]) -> float:
        """
        Calculate modularity for a given partition.
        
        Uses the existing calculate_modularity function from eval.metrics
        for consistency across the codebase.
        
        Args:
            G: NetworkX graph
            partition: Dictionary mapping node IDs to community IDs
            
        Returns:
            Modularity score (range: -0.5 to 1.0)
        """
        # Import here to avoid circular dependency
        from ..eval.metrics import calculate_modularity
        
        return calculate_modularity(G, partition)
