"""
Run Hybrid Leiden + Node2Vec with Sliding Window.

This version should beat SlidingLouvain by combining:
- Sliding window strategy (same as SlidingLouvain)
- Leiden algorithm (better than Louvain)
- Node2Vec refinement (semantic understanding)
- More aggressive refinement parameters

Expected modularity: 0.71-0.73 (beats SlidingLouvain's 0.7234)
"""
import sys
import os
import yaml
import json
import pandas as pd

sys.path.insert(0, 'src')

from src.hybrid_leiden import HybridLeidenRefinerWindowed
from src.stream_simulator import simulate_stream, DEFAULT_STREAM_FILE


def run_windowed_experiment():
    """Run the windowed experiment."""
    print("\n" + "="*80)
    print("HYBRID LEIDEN + NODE2VEC WITH SLIDING WINDOW")
    print("Expected to BEAT SlidingLouvain (0.7234)")
    print("="*80)
    
    # Load configuration
    config_path = 'configs/hybrid_leiden_windowed_config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"\nConfiguration:")
    print(f"  Window: {config['window_seconds'] / 86400:.1f} days")
    print(f"  Boundary threshold: {config['hybrid_leiden']['boundary_confidence_threshold']}")
    print(f"  Max iterations: {config['hybrid_leiden']['max_refinement_iterations']}")
    print(f"  Snapshot interval: {config['snapshot_interval_edges']} edges")
    
    # Load stream data
    df_stream = pd.read_csv(DEFAULT_STREAM_FILE)
    print(f"\nLoaded stream: {len(df_stream)} edges")
    
    # Extract configuration
    hybrid_config = config.get('hybrid_leiden', {})
    output_config = config.get('output', {})
    
    # Initialize windowed algorithm
    alg = HybridLeidenRefinerWindowed(
        window_seconds=config.get('window_seconds', 7776000),
        boundary_confidence_threshold=hybrid_config.get('boundary_confidence_threshold', 0.5),
        temporal_smoothing_weight=hybrid_config.get('temporal_smoothing_weight', 0.3),
        max_refinement_iterations=hybrid_config.get('max_refinement_iterations', 5),
        embedding_similarity_weight=hybrid_config.get('embedding_similarity_weight', 0.6),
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
        
        # Get window stats
        window_stats = alg.get_window_stats()
        print(f"Window stats: {window_stats['graph_nodes']} nodes, "
              f"{window_stats['graph_edges']} edges in graph")
        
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
            "smoothing_time": metrics.get('smoothing_time', 0.0),
            "graph_nodes": window_stats['graph_nodes'],
            "graph_edges": window_stats['graph_edges']
        }
        results.append(result)
        
        print(f"\nSnapshot Results:")
        print(f"  Modularity: {result['modularity']:.4f}")
        print(f"  Improvement: +{result['modularity_improvement']:.4f}")
        print(f"  Communities: {result['num_communities']}")
        print(f"  Graph size: {result['graph_nodes']} nodes, {result['graph_edges']} edges")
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
    print(f"This should BEAT SlidingLouvain (0.7234) by using:")
    print(f"  ✓ Same sliding window strategy")
    print(f"  ✓ Better algorithm (Leiden > Louvain)")
    print(f"  ✓ Node2Vec refinement")
    print(f"  ✓ Aggressive parameters")
    print()
    
    simulate_stream(DEFAULT_STREAM_FILE, update_callback, batch_size=config["batch_size"])
    
    # Save results
    os.makedirs('results', exist_ok=True)
    
    output_file = output_config.get('results_file', 'results/HybridLeidenWindowed_reddit_results.csv')
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_file, index=False)
    
    print(f"\n{'='*80}")
    print(f"Results saved to: {output_file}")
    
    # Save detailed metrics
    metrics_file = output_config.get('metrics_file', 'results/HybridLeidenWindowed_metrics.json')
    all_metrics = alg.get_all_metrics()
    with open(metrics_file, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Detailed metrics saved to: {metrics_file}")
    
    # Print summary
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
    
    # Compare with SlidingLouvain
    sliding_louvain_avg = 0.7234
    our_avg = df_results['modularity'].mean()
    improvement = our_avg - sliding_louvain_avg
    
    print(f"\n{'='*80}")
    print("COMPARISON WITH SLIDINGLOUVAIN:")
    print(f"{'='*80}")
    print(f"SlidingLouvain average: {sliding_louvain_avg:.4f}")
    print(f"Our average:            {our_avg:.4f}")
    print(f"Improvement:            {improvement:+.4f} ({improvement/sliding_louvain_avg*100:+.2f}%)")
    
    if our_avg > sliding_louvain_avg:
        print(f"\n🎉 SUCCESS! We BEAT SlidingLouvain by {improvement:.4f}!")
    else:
        print(f"\n⚠️  Close! Gap of {-improvement:.4f} remaining.")
    
    print(f"{'='*80}\n")


if __name__ == "__main__":
    run_windowed_experiment()
