"""
Hybrid Leiden + Node2Vec Refinement for Dynamic Community Detection.

This package implements a hybrid algorithm that combines:
1. Leiden algorithm for high-quality baseline clustering (Q ≈ 0.70)
2. Node2Vec embeddings for semantic similarity
3. Boundary node refinement for modularity improvement
4. Temporal smoothing for streaming stability

Target modularity: 0.72-0.75 on Reddit social network data.
"""

from .hybrid_refiner import HybridLeidenRefiner
from .hybrid_refiner_windowed import HybridLeidenRefinerWindowed

__all__ = ['HybridLeidenRefiner', 'HybridLeidenRefinerWindowed']
__version__ = '1.0.0'
