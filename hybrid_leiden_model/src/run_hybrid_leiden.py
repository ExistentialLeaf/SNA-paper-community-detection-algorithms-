"""
Execution script for Hybrid Leiden + Node2Vec Refinement algorithm.
"""
import os
import sys
import yaml
import json
import argparse
import pandas as pd
import networkx as nx
from typing import Dict, Any

from .hybrid_leiden import HybridLeidenRefiner
from .stream_simulator import simulate_stream, DEFAULT_STREAM_FILE
from .eval.metrics import calculate_modularity


SRC_DIR = os.path.dirname(__file__)
CONFIG_PATH = os.path.join(SRC_DIR, "..", "configs", "hybrid_leiden_config.yaml")
RESULTS_DIR = os.path.join(SRC_DIR, "..", "results")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def run_hybrid_leiden(stream_path: str, config: Dict[str, Any], output_file: str = None):
    """
    Run Hybrid Leiden + Node2Vec algorithm on streaming graph data.
    
    Args:
        stream_path: Path to stream CSV file
        config: Configuration dictionary
        output_file: Optional output file path override
    """
    print("\n" + "="*80)
    print("Hybrid Leiden + Node2Vec Refinement Algorithm")
    print("="*80)
    
    # Load stream data
    df_stream = pd.read_csv(stream_path)
    print(f"\nLoaded stream: {len(df_stream)} edges")
    
    # Extract configuration
    hybrid_config = config.get('hybrid_leiden', {})
    output_config = config.get('output', {})
    
    # Initialize algorithm
    alg = HybridLeidenRefiner(
        boundary_confidence_threshold=hybrid_config.get('boundary_confidence_threshold', 0.6),
        temporal_smoothing_weight=hybrid_config.get('temporal_smoothing_weight', 0.3),
        max_refinement_iterations=hybrid_config.get('max_refinement_iterations', 3),
        embedding_similarity_weight=hybrid_config.get('embedding_similarity_weight', 0.5),
        temporal_stability_threshold=hybrid_config.get('temporal_stability_threshold', 0.7),
        min_nodes_for_refinement=hybrid_config.get('min_nodes_for_refinement', 10),
        random_state=hybrid_config.get('random_state', 42)
    )
    
    # Initialize with all nodes
    all_nodes = list(set(df_stream["src"]) | set(df_stream["dst"]))
    alg.initialize(all_nodes)
    
    # Results storage
    results = []
    
    # Snapshot callback
    def snapshot_callback(ts, edges):
        """Called at each snapshot interval."""
        print(f"\n{'='*80}")
        print(f"Snapshot at t={ts}, edges processed={edges}")
        print(f"{'='*80}")
        
        # Generate partition
        partition = alg.snapshot()
        
        # Get metrics
        metrics = alg.get_performance_metrics()
        
        # Store results
        result = {
            "ts": ts,
            "edges_processed": edges,
            "modularity": metrics.get('final_modularity', 0.0),
            "num_communities": metrics.get('num_communities', 0),
            "leiden_modularity": metrics.get('leiden_modularity', 0.0),
            "refined_modularity": metrics.get('refined_modularity', 0.0),
            "modularity_improvement": metrics.get('modularity_improvement', 0.0),
            "num_boundary_nodes": metrics.get('num_boundary_nodes', 0),
            "num_nodes_refined": metrics.get('num_nodes_refined', 0),
            "temporal_stability_ari": metrics.get('temporal_stability_ari', 0.0),
            "total_time": metrics.get('total_time', 0.0),
            "leiden_time": metrics.get('leiden_time', 0.0),
            "embedding_time": metrics.get('embedding_time', 0.0),
            "refinement_time": metrics.get('refinement_time', 0.0),
            "smoothing_time": metrics.get('smoothing_time', 0.0)
        }
        results.append(result)
        
        print(f"\nSnapshot Results:")
        print(f"  Modularity: {result['modularity']:.4f}")
        print(f"  Improvement: +{result['modularity_improvement']:.4f}")
        print(f"  Communities: {result['num_communities']}")
        print(f"  Temporal Stability (ARI): {result['temporal_stability_ari']:.4f}")
        print(f"  Processing Time: {result['total_time']:.2f}s")
    
    # Edge update callback
    processed = 0
    def update_callback(ts, u, v, w):
        """Called for each edge."""
        nonlocal processed
        alg.process_edge(ts, u, v, w)
        processed += 1
        
        # Snapshot at intervals
        if (processed % config["snapshot_interval_edges"] == 0 or 
            processed == len(df_stream)):
            snapshot_callback(ts, processed)
    
    # Run simulation
    print(f"\nStarting simulation...")
    print(f"Snapshot interval: {config['snapshot_interval_edges']} edges")
    print(f"Batch size: {config['batch_size']}")
    
    simulate_stream(stream_path, update_callback, batch_size=config["batch_size"])
    
    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Determine output file
    if output_file is None:
        output_file = output_config.get('results_file', 'results/HybridLeiden_reddit_results.csv')
    
    output_path = os.path.join(SRC_DIR, "..", output_file)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save CSV results
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_path, index=False)
    print(f"\n{'='*80}")
    print(f"Results saved to: {output_path}")
    
    # Save detailed metrics JSON
    metrics_file = output_config.get('metrics_file', 'results/HybridLeiden_metrics.json')
    metrics_path = os.path.join(SRC_DIR, "..", metrics_file)
    
    all_metrics = alg.get_all_metrics()
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Detailed metrics saved to: {metrics_path}")
    
    # Print summary statistics
    print(f"\n{'='*80}")
    print("Summary Statistics:")
    print(f"{'='*80}")
    print(f"Total snapshots: {len(results)}")
    print(f"Average modularity: {df_results['modularity'].mean():.4f}")
    print(f"Final modularity: {df_results['modularity'].iloc[-1]:.4f}")
    print(f"Average improvement: +{df_results['modularity_improvement'].mean():.4f}")
    print(f"Average communities: {df_results['num_communities'].mean():.1f}")
    print(f"Average temporal stability (ARI): {df_results['temporal_stability_ari'].mean():.4f}")
    print(f"Average processing time: {df_results['total_time'].mean():.2f}s")
    print(f"{'='*80}\n")


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description='Run Hybrid Leiden + Node2Vec Refinement algorithm'
    )
    parser.add_argument(
        '--config', 
        type=str, 
        default=CONFIG_PATH,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--stream', 
        type=str, 
        default=DEFAULT_STREAM_FILE,
        help='Path to stream CSV file'
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default=None,
        help='Output CSV file path (overrides config)'
    )
    parser.add_argument(
        '--boundary-threshold',
        type=float,
        default=None,
        help='Boundary confidence threshold (overrides config)'
    )
    parser.add_argument(
        '--max-iterations',
        type=int,
        default=None,
        help='Maximum refinement iterations (overrides config)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Apply command-line overrides
    if args.boundary_threshold is not None:
        config['hybrid_leiden']['boundary_confidence_threshold'] = args.boundary_threshold
    if args.max_iterations is not None:
        config['hybrid_leiden']['max_refinement_iterations'] = args.max_iterations
    
    # Run algorithm
    run_hybrid_leiden(args.stream, config, args.output)


if __name__ == "__main__":
    main()
