"""
Main Hybrid Leiden + Node2Vec Refiner orchestrator.
"""
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
import time
import networkx as nx
import logging

from .leiden_clusterer import LeidenClusterer
from .boundary_identifier import BoundaryNodeIdentifier
from .refinement_engine import EmbeddingRefinementEngine
from .temporal_smoother import TemporalSmoother
from ..embeddings.enhanced_node2vec import EnhancedEmbeddingGenerator


@dataclass
class PerformanceMetrics:
    """Performance metrics for a single snapshot."""
    timestamp: float
    edges_processed: int
    
    # Modularity metrics
    leiden_modularity: float
    refined_modularity: float
    final_modularity: float
    modularity_improvement: float
    
    # Community structure
    num_communities: int
    num_boundary_nodes: int
    num_nodes_refined: int
    
    # Refinement details
    refinement_iterations: int
    moves_per_iteration: List[int]
    
    # Temporal metrics
    temporal_stability_ari: float
    
    # Timing
    leiden_time: float
    embedding_time: float
    refinement_time: float
    smoothing_time: float
    total_time: float


class HybridLeidenRefiner:
    """
    Hybrid Leiden + Node2Vec Refinement algorithm for dynamic community detection.
    
    Combines:
    1. Leiden algorithm for high-quality baseline clustering
    2. Node2Vec embeddings for semantic similarity
    3. Boundary node refinement for modularity improvement
    4. Temporal smoothing for streaming stability
    """
    
    def __init__(self,
                 boundary_confidence_threshold: float = 0.6,
                 temporal_smoothing_weight: float = 0.3,
                 max_refinement_iterations: int = 3,
                 embedding_similarity_weight: float = 0.5,
                 temporal_stability_threshold: float = 0.7,
                 min_nodes_for_refinement: int = 10,
                 random_state: int = 42):
        """
        Initialize Hybrid Leiden Refiner.
        
        Args:
            boundary_confidence_threshold: Threshold for boundary node identification
            temporal_smoothing_weight: Weight for temporal consistency
            max_refinement_iterations: Maximum refinement iterations
            embedding_similarity_weight: Weight for embedding similarity in refinement
            temporal_stability_threshold: Stability threshold for temporal smoothing
            min_nodes_for_refinement: Minimum nodes required for refinement
            random_state: Random seed for reproducibility
        """
        self.boundary_confidence_threshold = boundary_confidence_threshold
        self.temporal_smoothing_weight = temporal_smoothing_weight
        self.max_refinement_iterations = max_refinement_iterations
        self.embedding_similarity_weight = embedding_similarity_weight
        self.temporal_stability_threshold = temporal_stability_threshold
        self.min_nodes_for_refinement = min_nodes_for_refinement
        self.random_state = random_state
        
        # Initialize components
        self.leiden_clusterer = LeidenClusterer(random_state=random_state)
        self.boundary_identifier = BoundaryNodeIdentifier()
        self.refinement_engine = EmbeddingRefinementEngine(random_state=random_state)
        self.temporal_smoother = TemporalSmoother()
        self.embedding_generator = EnhancedEmbeddingGenerator(seed=random_state)
        
        # State
        self.G = nx.Graph()
        self.prev_partition: Optional[Dict[Any, int]] = None
        self.prev_embeddings: Optional[Dict[str, List[float]]] = None
        self.metrics_history: List[PerformanceMetrics] = []
        self.edges_processed = 0
        
        # Logging
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def initialize(self, nodes: List[Any]) -> None:
        """
        Initialize with the set of all nodes.
        
        Args:
            nodes: List of node IDs
        """
        # For compatibility with baseline interface
        # Nodes will be added as edges arrive
        pass
    
    def process_edge(self, ts: float, u: Any, v: Any, weight: float = 1.0) -> None:
        """
        Process a single edge update (streaming interface).
        
        Args:
            ts: Timestamp
            u: Source node
            v: Target node
            weight: Edge weight
        """
        # Convert to strings for consistency
        u, v = str(u), str(v)
        
        # Update graph
        if self.G.has_edge(u, v):
            self.G[u][v]['weight'] += float(weight)
        else:
            self.G.add_edge(u, v, weight=float(weight))
        
        self.edges_processed += 1
    
    def snapshot(self) -> Dict[Any, int]:
        """
        Generate community partition for current graph state.
        
        Executes the full hybrid pipeline:
        1. Leiden clustering
        2. Node2Vec embedding generation
        3. Boundary node identification
        4. Embedding-based refinement
        5. Temporal smoothing
        
        Returns:
            Dictionary mapping node IDs to community IDs
        """
        start_time = time.time()
        
        # Check if graph is too small
        if self.G.number_of_nodes() < self.min_nodes_for_refinement:
            self.logger.info(
                f"Graph too small ({self.G.number_of_nodes()} nodes) - "
                "returning single community"
            )
            partition = {node: 0 for node in self.G.nodes()}
            return partition
        
        self.logger.info(
            f"\n{'='*60}\n"
            f"Processing snapshot: {self.G.number_of_nodes()} nodes, "
            f"{self.G.number_of_edges()} edges\n"
            f"{'='*60}"
        )
        
        # Step 1: Leiden clustering
        leiden_start = time.time()
        try:
            leiden_partition = self.leiden_clusterer.cluster(self.G)
            leiden_modularity = self.leiden_clusterer.calculate_modularity(self.G, leiden_partition)
            leiden_time = time.time() - leiden_start
            
            self.logger.info(
                f"Leiden clustering: Q={leiden_modularity:.4f}, "
                f"{len(set(leiden_partition.values()))} communities, "
                f"time={leiden_time:.2f}s"
            )
        except Exception as e:
            self.logger.error(f"Leiden clustering failed: {e}")
            # Return empty partition
            return {}
        
        # Step 2: Generate Node2Vec embeddings
        embedding_start = time.time()
        try:
            embeddings = self.embedding_generator.generate_embeddings(
                self.G, self.prev_embeddings
            )
            embedding_time = time.time() - embedding_start
            
            self.logger.info(
                f"Node2Vec embeddings: {len(embeddings)} nodes, "
                f"time={embedding_time:.2f}s"
            )
        except Exception as e:
            self.logger.warning(f"Embedding generation failed: {e}. Skipping refinement.")
            embeddings = {}
            embedding_time = time.time() - embedding_start
        
        # Step 3: Identify boundary nodes
        boundary_nodes, confidence_scores = self.boundary_identifier.identify_boundary_nodes(
            self.G, leiden_partition, self.boundary_confidence_threshold
        )
        
        # Step 4: Refine partition using embeddings
        refinement_start = time.time()
        if embeddings and boundary_nodes:
            refined_partition, refinement_metrics = self.refinement_engine.refine_partition(
                self.G, leiden_partition, embeddings, boundary_nodes,
                self.max_refinement_iterations, self.embedding_similarity_weight
            )
            refined_modularity = self.leiden_clusterer.calculate_modularity(self.G, refined_partition)
            refinement_time = time.time() - refinement_start
        else:
            refined_partition = leiden_partition.copy()
            refined_modularity = leiden_modularity
            refinement_metrics = {
                'iterations': 0,
                'moves_per_iteration': [],
                'total_moves': 0,
                'modularity_improvement': 0.0
            }
            refinement_time = 0.0
            self.logger.info("Skipping refinement (no embeddings or boundary nodes)")
        
        # Step 5: Apply temporal smoothing
        smoothing_start = time.time()
        if self.prev_partition:
            final_partition = self.temporal_smoother.apply_smoothing(
                self.G, refined_partition, self.prev_partition,
                self.temporal_smoothing_weight, self.temporal_stability_threshold
            )
            final_modularity = self.leiden_clusterer.calculate_modularity(self.G, final_partition)
            
            # Calculate temporal stability
            stability_metrics = self.temporal_smoother.calculate_temporal_stability_metrics(
                final_partition, self.prev_partition
            )
            temporal_stability_ari = stability_metrics['ari']
            smoothing_time = time.time() - smoothing_start
        else:
            final_partition = refined_partition.copy()
            final_modularity = refined_modularity
            temporal_stability_ari = 0.0
            smoothing_time = 0.0
            self.logger.info("Skipping temporal smoothing (no previous partition)")
        
        # Calculate total time
        total_time = time.time() - start_time
        
        # Store metrics
        metrics = PerformanceMetrics(
            timestamp=time.time(),
            edges_processed=self.edges_processed,
            leiden_modularity=leiden_modularity,
            refined_modularity=refined_modularity,
            final_modularity=final_modularity,
            modularity_improvement=final_modularity - leiden_modularity,
            num_communities=len(set(final_partition.values())),
            num_boundary_nodes=len(boundary_nodes),
            num_nodes_refined=refinement_metrics['total_moves'],
            refinement_iterations=refinement_metrics['iterations'],
            moves_per_iteration=refinement_metrics['moves_per_iteration'],
            temporal_stability_ari=temporal_stability_ari,
            leiden_time=leiden_time,
            embedding_time=embedding_time,
            refinement_time=refinement_time,
            smoothing_time=smoothing_time,
            total_time=total_time
        )
        
        self.metrics_history.append(metrics)
        
        # Log final results
        self.logger.info(
            f"\n{'='*60}\n"
            f"Snapshot complete:\n"
            f"  Final modularity: {final_modularity:.4f}\n"
            f"  Improvement: +{final_modularity - leiden_modularity:.4f}\n"
            f"  Communities: {metrics.num_communities}\n"
            f"  Boundary nodes: {metrics.num_boundary_nodes}\n"
            f"  Nodes refined: {metrics.num_nodes_refined}\n"
            f"  Temporal stability (ARI): {temporal_stability_ari:.4f}\n"
            f"  Total time: {total_time:.2f}s\n"
            f"{'='*60}\n"
        )
        
        # Update state for next snapshot
        self.prev_partition = final_partition.copy()
        self.prev_embeddings = embeddings.copy() if embeddings else None
        
        return final_partition
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Return detailed performance metrics for the last snapshot.
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.metrics_history:
            return {}
        
        return asdict(self.metrics_history[-1])
    
    def get_all_metrics(self) -> List[Dict[str, Any]]:
        """
        Return all performance metrics across snapshots.
        
        Returns:
            List of metric dictionaries
        """
        return [asdict(m) for m in self.metrics_history]
