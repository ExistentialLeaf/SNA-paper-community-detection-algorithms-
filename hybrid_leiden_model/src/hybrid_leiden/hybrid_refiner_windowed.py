"""
Hybrid Leiden + Node2Vec Refiner with Sliding Time Window.

This version maintains a sliding time window (like SlidingLouvain) but uses
the superior Leiden algorithm with Node2Vec refinement.
"""
from typing import Dict, Any, List, Optional, Tuple
from collections import deque, defaultdict
import networkx as nx
import logging

from .hybrid_refiner import HybridLeidenRefiner, PerformanceMetrics


class HybridLeidenRefinerWindowed(HybridLeidenRefiner):
    """
    Hybrid Leiden + Node2Vec with sliding time window.
    
    Maintains only edges within a time window (e.g., 90 days), removing old edges
    to keep graph size and density constant. This approach combines:
    - Sliding window strategy (like SlidingLouvain)
    - Leiden algorithm (better than Louvain)
    - Node2Vec refinement (semantic understanding)
    - Temporal smoothing (stability)
    
    Expected to outperform SlidingLouvain due to superior algorithm + refinement.
    """
    
    def __init__(self,
                 window_seconds: float = 7776000,  # 90 days (same as SlidingLouvain)
                 **kwargs):
        """
        Initialize windowed Hybrid Leiden Refiner.
        
        Args:
            window_seconds: Time window in seconds (default: 90 days = 7,776,000 seconds)
            **kwargs: All other parameters passed to HybridLeidenRefiner
        """
        super().__init__(**kwargs)
        
        self.window_seconds = window_seconds
        self.edge_buffer = deque()  # Stores (timestamp, u, v, weight)
        self.edge_weights = defaultdict(float)  # Tracks cumulative weights
        self.current_ts = 0.0
        
        self.logger.info(f"Sliding window enabled: {window_seconds / 86400:.1f} days")
    
    def _edge_key(self, u: Any, v: Any) -> Tuple[str, str]:
        """Create consistent edge key (sorted tuple)."""
        u, v = str(u), str(v)
        return (u, v) if u <= v else (v, u)
    
    def _expire_old_edges(self, current_ts: float):
        """
        Remove edges that fall outside the time window.
        
        This keeps the graph size roughly constant by removing old edges
        as new ones are added.
        
        Args:
            current_ts: Current timestamp
        """
        limit = current_ts - self.window_seconds
        expired_count = 0
        
        while self.edge_buffer and self.edge_buffer[0][0] < limit:
            old_ts, u, v, w = self.edge_buffer.popleft()
            key = self._edge_key(u, v)
            
            # Decrease weight
            self.edge_weights[key] -= w
            
            if self.edge_weights[key] <= 0.0:
                # Remove edge completely
                u_s, v_s = key
                if self.G.has_edge(u_s, v_s):
                    self.G.remove_edge(u_s, v_s)
                    expired_count += 1
                
                # Clean up weight tracking
                if key in self.edge_weights:
                    del self.edge_weights[key]
            else:
                # Update edge weight
                u_s, v_s = key
                if self.G.has_edge(u_s, v_s):
                    self.G[u_s][v_s]['weight'] = self.edge_weights[key]
        
        if expired_count > 0:
            self.logger.debug(f"Expired {expired_count} edges outside window")
    
    def process_edge(self, ts: float, u: Any, v: Any, weight: float = 1.0):
        """
        Process edge with sliding window logic.
        
        First expires old edges, then adds the new edge.
        
        Args:
            ts: Timestamp
            u: Source node
            v: Target node
            weight: Edge weight
        """
        self.current_ts = ts
        
        # Expire old edges first
        self._expire_old_edges(ts)
        
        # Add to buffer
        self.edge_buffer.append((ts, u, v, weight))
        
        # Update graph
        u, v = str(u), str(v)
        key = self._edge_key(u, v)
        self.edge_weights[key] += weight
        
        u_s, v_s = key
        if self.G.has_edge(u_s, v_s):
            self.G[u_s][v_s]['weight'] = self.edge_weights[key]
        else:
            self.G.add_edge(u_s, v_s, weight=self.edge_weights[key])
        
        self.edges_processed += 1
    
    def get_window_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the sliding window.
        
        Returns:
            Dictionary with window statistics
        """
        if not self.edge_buffer:
            return {
                'window_size_seconds': self.window_seconds,
                'window_size_days': self.window_seconds / 86400,
                'edges_in_buffer': 0,
                'oldest_edge_age': 0,
                'newest_edge_age': 0
            }
        
        oldest_ts = self.edge_buffer[0][0]
        newest_ts = self.edge_buffer[-1][0]
        
        return {
            'window_size_seconds': self.window_seconds,
            'window_size_days': self.window_seconds / 86400,
            'edges_in_buffer': len(self.edge_buffer),
            'oldest_edge_age': (self.current_ts - oldest_ts) / 86400,  # days
            'newest_edge_age': (self.current_ts - newest_ts) / 86400,  # days
            'graph_nodes': self.G.number_of_nodes(),
            'graph_edges': self.G.number_of_edges()
        }
