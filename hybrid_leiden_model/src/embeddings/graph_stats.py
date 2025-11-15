"""
Graph statistics analyzer for dynamic parameter optimization.
"""
from dataclasses import dataclass
from typing import Dict, Any
import networkx as nx
import numpy as np


@dataclass
class GraphStats:
    """Statistics about graph structure for parameter optimization."""
    num_nodes: int
    num_edges: int
    density: float
    avg_clustering: float
    avg_degree: float
    degree_variance: float
    modularity_estimate: float
    temporal_stability: float = 0.0


@dataclass
class EmbeddingParams:
    """Optimized parameters for Node2Vec embedding generation."""
    dimensions: int
    num_walks: int
    walk_length: int
    p: float  # return parameter
    q: float  # in-out parameter
    window_size: int
    epochs: int


def calculate_graph_stats(G: nx.Graph, prev_stats: GraphStats = None) -> GraphStats:
    """Calculate comprehensive graph statistics for parameter optimization."""
    if G.number_of_nodes() == 0:
        return GraphStats(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    
    # Basic structural metrics
    density = nx.density(G)
    
    # Clustering coefficient (handle disconnected components)
    try:
        avg_clustering = nx.average_clustering(G)
    except:
        avg_clustering = 0.0
    
    # Degree statistics
    degrees = [d for n, d in G.degree()]
    avg_degree = np.mean(degrees) if degrees else 0.0
    degree_variance = np.var(degrees) if len(degrees) > 1 else 0.0
    
    # Estimate modularity using simple community detection
    modularity_estimate = 0.0
    try:
        # Use simple connected components as proxy for modularity
        components = list(nx.connected_components(G))
        if len(components) > 1:
            # Multiple components suggest some community structure
            modularity_estimate = min(0.8, len(components) / num_nodes * 10)
        else:
            # Single component - estimate based on clustering coefficient
            modularity_estimate = min(0.6, avg_clustering * 1.5)
    except:
        modularity_estimate = 0.0
    
    # Temporal stability (if previous stats available)
    temporal_stability = 0.0
    if prev_stats is not None:
        # Calculate stability based on structural changes
        node_change = abs(num_nodes - prev_stats.num_nodes) / max(prev_stats.num_nodes, 1)
        edge_change = abs(num_edges - prev_stats.num_edges) / max(prev_stats.num_edges, 1)
        density_change = abs(density - prev_stats.density)
        clustering_change = abs(avg_clustering - prev_stats.avg_clustering)
        
        # Stability is inverse of change (higher stability = lower change)
        temporal_stability = 1.0 - min(1.0, (node_change + edge_change + density_change + clustering_change) / 4)
    
    return GraphStats(
        num_nodes=num_nodes,
        num_edges=num_edges,
        density=density,
        avg_clustering=avg_clustering,
        avg_degree=avg_degree,
        degree_variance=degree_variance,
        modularity_estimate=modularity_estimate,
        temporal_stability=temporal_stability
    )


def optimize_embedding_parameters(stats: GraphStats) -> EmbeddingParams:
    """Optimize Node2Vec parameters based on graph characteristics."""
    
    # Adaptive embedding dimensions based on graph size and complexity
    if stats.num_nodes < 1000:
        base_dim = 64
    elif stats.num_nodes < 5000:
        base_dim = 128
    elif stats.num_nodes < 20000:
        base_dim = 192
    else:
        base_dim = 256
    
    # Adjust dimensions based on graph complexity
    complexity_factor = (stats.density + stats.avg_clustering + stats.modularity_estimate) / 3
    dimensions = int(base_dim * (0.8 + 0.4 * complexity_factor))
    dimensions = max(64, min(256, dimensions))  # Clamp to reasonable range
    
    # Optimize p and q for community detection
    # Lower q encourages exploration (better for community detection)
    # p controls return probability
    if stats.modularity_estimate > 0.4:
        # Strong community structure - encourage local exploration
        p = 0.5
        q = 2.0
    elif stats.avg_clustering > 0.3:
        # Moderate clustering - balanced exploration
        p = 1.0
        q = 1.5
    else:
        # Low clustering - more global exploration
        p = 1.5
        q = 0.8
    
    # Adaptive walk parameters
    # More walks for larger, more complex graphs
    if stats.num_nodes < 1000:
        num_walks = 10
        walk_length = 20
    elif stats.num_nodes < 5000:
        num_walks = 15
        walk_length = 30
    else:
        num_walks = 20
        walk_length = 40
    
    # Adjust based on graph density
    if stats.density > 0.1:  # Dense graph
        walk_length = int(walk_length * 0.8)  # Shorter walks
        num_walks = int(num_walks * 1.2)  # More walks
    elif stats.density < 0.01:  # Sparse graph
        walk_length = int(walk_length * 1.3)  # Longer walks
        num_walks = max(8, int(num_walks * 0.8))  # Fewer walks
    
    # Window size and epochs
    window_size = max(5, min(15, int(walk_length * 0.3)))
    
    # More epochs for complex graphs
    if stats.modularity_estimate > 0.3 or stats.avg_clustering > 0.2:
        epochs = 3
    else:
        epochs = 2
    
    return EmbeddingParams(
        dimensions=dimensions,
        num_walks=num_walks,
        walk_length=walk_length,
        p=p,
        q=q,
        window_size=window_size,
        epochs=epochs
    )


def recommend_clustering_method(stats: GraphStats) -> str:
    """Recommend clustering method based on graph characteristics."""
    
    # For small graphs, use KMeans
    if stats.num_nodes < 500:
        return "kmeans"
    
    # For graphs with strong community structure, use Louvain on embeddings
    if stats.modularity_estimate > 0.4:
        return "louvain_embedding"
    
    # For dense graphs with high clustering, use spectral
    if stats.density > 0.05 and stats.avg_clustering > 0.3:
        return "spectral"
    
    # Default to KMeans for moderate cases
    return "kmeans"


def estimate_optimal_clusters(stats: GraphStats) -> int:
    """Estimate optimal number of clusters based on graph structure."""
    
    # Base estimate from graph size
    if stats.num_nodes < 100:
        base_clusters = max(2, stats.num_nodes // 10)
    elif stats.num_nodes < 1000:
        base_clusters = max(5, stats.num_nodes // 50)
    elif stats.num_nodes < 5000:
        base_clusters = max(10, stats.num_nodes // 100)
    else:
        base_clusters = max(20, stats.num_nodes // 200)
    
    # Adjust based on modularity estimate
    if stats.modularity_estimate > 0.5:
        # Strong community structure - more clusters
        base_clusters = int(base_clusters * 1.5)
    elif stats.modularity_estimate < 0.2:
        # Weak community structure - fewer clusters
        base_clusters = int(base_clusters * 0.7)
    
    # Adjust based on clustering coefficient
    if stats.avg_clustering > 0.4:
        base_clusters = int(base_clusters * 1.2)
    elif stats.avg_clustering < 0.1:
        base_clusters = int(base_clusters * 0.8)
    
    return max(2, min(200, base_clusters))  # Reasonable bounds