"""
Enhanced Node2Vec implementation with dynamic parameters and community-aware walks.
"""
import random
from typing import Dict, Any, List, Optional, Tuple
import networkx as nx
from gensim.models import Word2Vec
import numpy as np
from scipy.spatial.distance import cosine
from .graph_stats import GraphStats, EmbeddingParams, calculate_graph_stats, optimize_embedding_parameters


class EnhancedEmbeddingGenerator:
    """Enhanced embedding generator with dynamic parameter optimization."""
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.prev_stats: Optional[GraphStats] = None
        self.prev_model: Optional[Word2Vec] = None
        
    def generate_embeddings(self, G: nx.Graph, prev_embeddings: Optional[Dict] = None) -> Dict[str, List[float]]:
        """Generate optimized embeddings for the graph."""
        
        # Calculate graph statistics
        stats = calculate_graph_stats(G, self.prev_stats)
        self.prev_stats = stats
        
        # Optimize parameters based on graph characteristics
        params = optimize_embedding_parameters(stats)
        
        # Generate embeddings with optimized parameters
        if self.prev_model is not None and len(G.nodes()) > 0:
            # Use warm start for temporal consistency
            embeddings = self._warm_start_embeddings(G, params)
        else:
            # Generate fresh embeddings
            embeddings = self._generate_fresh_embeddings(G, params)
        
        return embeddings
    
    def _generate_fresh_embeddings(self, G: nx.Graph, params: EmbeddingParams) -> Dict[str, List[float]]:
        """Generate fresh embeddings with community-aware walks."""
        
        if G.number_of_nodes() == 0:
            return {}
        
        # Generate community-aware walks
        walks = self._generate_community_aware_walks(
            G, params.num_walks, params.walk_length, params.p, params.q
        )
        
        if not walks:
            # Fallback to zero embeddings
            return {str(n): [0.0] * params.dimensions for n in G.nodes()}
        
        # Train Word2Vec model
        self.prev_model = Word2Vec(
            sentences=walks,
            vector_size=params.dimensions,
            window=params.window_size,
            min_count=1,
            workers=2,
            epochs=params.epochs,
            sg=1,
            seed=self.seed,
        )
        
        # Extract embeddings
        embeddings = {}
        for n in G.nodes():
            node_str = str(n)
            if node_str in self.prev_model.wv:
                embeddings[node_str] = self.prev_model.wv[node_str].tolist()
            else:
                embeddings[node_str] = [0.0] * params.dimensions
        
        return embeddings
    
    def _warm_start_embeddings(self, G: nx.Graph, params: EmbeddingParams) -> Dict[str, List[float]]:
        """Generate embeddings using stability-enhanced warm start for temporal consistency."""
        
        if G.number_of_nodes() == 0:
            return {}
        
        # Store previous embeddings for stability regularization
        prev_embeddings = {}
        if self.prev_model:
            for node in G.nodes():
                node_str = str(node)
                if node_str in self.prev_model.wv:
                    prev_embeddings[node_str] = self.prev_model.wv[node_str].copy()
        
        # Generate walks for new graph (reduced for warm start)
        walks = self._generate_community_aware_walks(
            G, max(6, params.num_walks // 2), params.walk_length, params.p, params.q
        )
        
        if not walks:
            return self._handle_empty_walks_fallback(G, params, prev_embeddings)
        
        try:
            # Stability-enhanced warm start training
            embeddings = self._stability_enhanced_training(G, walks, params, prev_embeddings)
            return embeddings
            
        except Exception:
            # Fallback to fresh training if warm start fails
            return self._generate_fresh_embeddings(G, params)
    
    def _stability_enhanced_training(self, G: nx.Graph, walks: List[List[str]], 
                                   params: EmbeddingParams, prev_embeddings: Dict) -> Dict[str, List[float]]:
        """Perform stability-enhanced training with regularization."""
        
        # Update vocabulary and train with reduced learning rate for stability
        self.prev_model.build_vocab(walks, update=True)
        
        # Reduce learning rate for stability (preserve previous representations)
        original_alpha = self.prev_model.alpha
        self.prev_model.alpha = original_alpha * 0.5  # Reduced learning rate
        
        # Train with fewer epochs for stability
        stability_epochs = max(1, params.epochs // 2)
        self.prev_model.train(walks, total_examples=len(walks), epochs=stability_epochs)
        
        # Restore original learning rate
        self.prev_model.alpha = original_alpha
        
        # Apply embedding alignment for temporal consistency
        embeddings = self._apply_embedding_alignment(G, params, prev_embeddings)
        
        return embeddings
    
    def _apply_embedding_alignment(self, G: nx.Graph, params: EmbeddingParams, 
                                 prev_embeddings: Dict) -> Dict[str, List[float]]:
        """Apply embedding alignment to maintain temporal consistency."""
        
        embeddings = {}
        alignment_strength = 0.3  # How much to preserve previous embeddings
        
        for n in G.nodes():
            node_str = str(n)
            
            if node_str in self.prev_model.wv:
                current_emb = self.prev_model.wv[node_str].copy()
                
                # Apply stability regularization if previous embedding exists
                if node_str in prev_embeddings:
                    prev_emb = prev_embeddings[node_str]
                    
                    # Weighted combination for stability
                    aligned_emb = (1 - alignment_strength) * current_emb + alignment_strength * prev_emb
                    embeddings[node_str] = aligned_emb.tolist()
                else:
                    embeddings[node_str] = current_emb.tolist()
            else:
                # Handle new nodes with neighbor-based initialization
                embeddings[node_str] = self._initialize_new_node_embedding(G, n, params, prev_embeddings)
        
        return embeddings
    
    def _initialize_new_node_embedding(self, G: nx.Graph, node: Any, params: EmbeddingParams, 
                                     prev_embeddings: Dict) -> List[float]:
        """Initialize embedding for new nodes using neighbor information."""
        
        node_str = str(node)
        neighbors = list(G.neighbors(node))
        
        if neighbors and prev_embeddings:
            # Use weighted average of neighbor embeddings
            neighbor_embeddings = []
            neighbor_weights = []
            
            for nb in neighbors:
                nb_str = str(nb)
                if nb_str in prev_embeddings:
                    neighbor_embeddings.append(prev_embeddings[nb_str])
                    # Weight by edge weight if available
                    weight = G[node][nb].get('weight', 1.0) if G.has_edge(node, nb) else 1.0
                    neighbor_weights.append(weight)
                elif self.prev_model and nb_str in self.prev_model.wv:
                    neighbor_embeddings.append(self.prev_model.wv[nb_str])
                    weight = G[node][nb].get('weight', 1.0) if G.has_edge(node, nb) else 1.0
                    neighbor_weights.append(weight)
            
            if neighbor_embeddings:
                # Weighted average
                neighbor_embeddings = np.array(neighbor_embeddings)
                neighbor_weights = np.array(neighbor_weights)
                neighbor_weights = neighbor_weights / neighbor_weights.sum()
                
                avg_embedding = np.average(neighbor_embeddings, axis=0, weights=neighbor_weights)
                
                # Add small random noise for diversity
                noise = np.random.normal(0, 0.1, avg_embedding.shape)
                return (avg_embedding + noise).tolist()
        
        # Fallback to random initialization
        return np.random.normal(0, 0.1, params.dimensions).tolist()
    
    def _handle_empty_walks_fallback(self, G: nx.Graph, params: EmbeddingParams, 
                                   prev_embeddings: Dict) -> Dict[str, List[float]]:
        """Handle case when no walks are generated."""
        
        embeddings = {}
        for n in G.nodes():
            node_str = str(n)
            
            # Try to use previous embedding
            if node_str in prev_embeddings:
                embeddings[node_str] = prev_embeddings[node_str].tolist()
            elif self.prev_model and node_str in self.prev_model.wv:
                embeddings[node_str] = self.prev_model.wv[node_str].tolist()
            else:
                # Initialize new node using neighbors
                embeddings[node_str] = self._initialize_new_node_embedding(G, n, params, prev_embeddings)
        
        return embeddings
    
    def calculate_embedding_stability(self, current_embeddings: Dict[str, List[float]], 
                                    prev_embeddings: Dict[str, List[float]]) -> float:
        """Calculate stability metric between current and previous embeddings."""
        
        if not prev_embeddings or not current_embeddings:
            return 0.0
        
        common_nodes = set(current_embeddings.keys()) & set(prev_embeddings.keys())
        if not common_nodes:
            return 0.0
        
        similarities = []
        for node in common_nodes:
            curr_emb = np.array(current_embeddings[node])
            prev_emb = np.array(prev_embeddings[node])
            
            # Calculate cosine similarity
            try:
                similarity = 1 - cosine(curr_emb, prev_emb)
                similarities.append(max(0, similarity))  # Clamp to [0, 1]
            except:
                similarities.append(0.0)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _generate_community_aware_walks(self, G: nx.Graph, num_walks: int, walk_length: int, 
                                      p: float, q: float) -> List[List[str]]:
        """Generate community-aware random walks."""
        
        random.seed(self.seed)
        nodes = [str(n) for n in G.nodes()]
        walks = []
        
        # Pre-compute clustering coefficients for community awareness
        clustering_coeffs = {}
        try:
            clustering_coeffs = nx.clustering(G)
        except:
            clustering_coeffs = {n: 0.0 for n in G.nodes()}
        
        for _ in range(num_walks):
            random.shuffle(nodes)
            for start_node in nodes:
                walk = self._community_aware_walk(G, start_node, walk_length, p, q, clustering_coeffs)
                if len(walk) > 1:  # Only add non-trivial walks
                    walks.append(walk)
        
        return walks
    
    def _community_aware_walk(self, G: nx.Graph, start: str, walk_length: int, 
                            p: float, q: float, clustering_coeffs: Dict) -> List[str]:
        """Generate a single community-aware random walk."""
        
        walk = [start]
        
        # Convert start to appropriate type for graph lookup
        start_node = self._convert_node_for_graph(start, G)
        if start_node not in G or G.degree(start_node) == 0:
            return walk
        
        prev = None
        curr = start_node
        
        for _ in range(1, walk_length):
            neighbors = list(G.neighbors(curr))
            if not neighbors:
                break
            
            if prev is None:
                # First step - prefer high clustering neighbors
                if len(neighbors) == 1:
                    next_node = neighbors[0]
                else:
                    # Weight by clustering coefficient for community awareness
                    weights = []
                    for nb in neighbors:
                        base_weight = 1.0
                        # Boost nodes with high clustering (likely in same community)
                        clustering_boost = clustering_coeffs.get(nb, 0.0) * 2.0
                        weights.append(base_weight + clustering_boost)
                    
                    # Normalize and sample
                    total_weight = sum(weights)
                    if total_weight > 0:
                        r = random.random() * total_weight
                        acc = 0.0
                        next_node = neighbors[-1]
                        for nb, w in zip(neighbors, weights):
                            acc += w
                            if acc >= r:
                                next_node = nb
                                break
                    else:
                        next_node = random.choice(neighbors)
            else:
                # Standard Node2Vec transition with community enhancement
                probs = []
                for nb in neighbors:
                    if nb == prev:
                        # Return to previous node
                        prob = 1.0 / p
                    elif G.has_edge(nb, prev):
                        # Stay in local neighborhood
                        prob = 1.0
                        # Boost if both nodes have high clustering (same community)
                        if (clustering_coeffs.get(nb, 0.0) > 0.3 and 
                            clustering_coeffs.get(prev, 0.0) > 0.3):
                            prob *= 1.5
                    else:
                        # Explore new area
                        prob = 1.0 / q
                        # Slight boost for high clustering nodes (potential new communities)
                        if clustering_coeffs.get(nb, 0.0) > 0.4:
                            prob *= 1.2
                    
                    probs.append(prob)
                
                # Sample next node
                sum_p = sum(probs)
                if sum_p <= 0:
                    next_node = random.choice(neighbors)
                else:
                    r = random.random() * sum_p
                    acc = 0.0
                    next_node = neighbors[-1]
                    for nb, pr in zip(neighbors, probs):
                        acc += pr
                        if acc >= r:
                            next_node = nb
                            break
            
            prev, curr = curr, next_node
            walk.append(str(curr))
        
        return walk
    
    def optimize_parameters(self, G: nx.Graph) -> EmbeddingParams:
        """Get optimized parameters for the current graph."""
        stats = calculate_graph_stats(G, self.prev_stats)
        return optimize_embedding_parameters(stats)
    
    def _convert_node_for_graph(self, node_str: str, G: nx.Graph):
        """Convert string node ID to appropriate type for graph lookup."""
        # Try different conversions
        if node_str in G:
            return node_str
        
        # Try integer conversion
        try:
            node_int = int(node_str)
            if node_int in G:
                return node_int
        except ValueError:
            pass
        
        # Try float conversion
        try:
            node_float = float(node_str)
            if node_float in G:
                return node_float
        except ValueError:
            pass
        
        # Return original string if no conversion works
        return node_str


def generate_enhanced_node2vec_embeddings(G: nx.Graph, prev_embeddings: Optional[Dict] = None,
                                        dimensions: int = None, num_walks: int = None, 
                                        walk_length: int = None, p: float = None, q: float = None,
                                        window_size: int = None, epochs: int = None,
                                        seed: int = 42) -> Dict[str, List[float]]:
    """
    Generate enhanced Node2Vec embeddings with automatic parameter optimization.
    
    If parameters are provided, they override the automatic optimization.
    """
    
    generator = EnhancedEmbeddingGenerator(seed=seed)
    
    # If all parameters are provided, use them directly
    if all(param is not None for param in [dimensions, num_walks, walk_length, p, q, window_size, epochs]):
        # Use provided parameters
        from .node2vec import generate_node2vec_embeddings
        return generate_node2vec_embeddings(
            G, dimensions=dimensions, num_walks=num_walks, walk_length=walk_length,
            p=p, q=q, window_size=window_size, epochs=epochs, seed=seed
        )
    else:
        # Use automatic optimization
        return generator.generate_embeddings(G, prev_embeddings)