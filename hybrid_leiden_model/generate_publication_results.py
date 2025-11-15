"""
Generate publication-ready results for Hybrid Leiden + Node2Vec algorithm.

This script:
1. Runs the full Reddit dataset experiment
2. Compares with baseline methods
3. Generates visualizations
4. Creates summary statistics
"""
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, 'src')

from src.run_hybrid_leiden import run_hybrid_leiden, load_config
from src.eval.metrics import compare_with_baselines

# Set style for publication-quality plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

def run_full_experiment():
    """Run the full experiment."""
    print("\n" + "="*80)
    print("STEP 1: Running Full Reddit Dataset Experiment")
    print("="*80)
    
    config = load_config('configs/hybrid_leiden_config.yaml')
    run_hybrid_leiden(
        'data/streams/reddit_hyperlinks_stream.csv',
        config,
        'results/HybridLeiden_reddit_results.csv'
    )
    
    print("\n✅ Full experiment completed!")

def compare_baselines():
    """Compare with baseline methods."""
    print("\n" + "="*80)
    print("STEP 2: Comparing with Baseline Methods")
    print("="*80)
    
    baseline_files = {
        'Louvain': 'results/LouvainSnapshot_reddit_results.csv',
        'FastLPA': 'results/FastLPA_reddit_results.csv',
        'SlidingLouvain': 'results/SlidingWindowLouvain_reddit_results.csv'
    }
    
    # Check which baselines exist
    available_baselines = {}
    for name, path in baseline_files.items():
        if os.path.exists(path):
            available_baselines[name] = path
            print(f"  ✓ Found {name} results")
        else:
            print(f"  ✗ Missing {name} results (run src/run_baselines.py)")
    
    if available_baselines:
        comparisons = compare_with_baselines(
            'results/HybridLeiden_reddit_results.csv',
            available_baselines
        )
        
        print("\n📊 Comparison Results:")
        for baseline, metrics in comparisons.items():
            if 'error' not in metrics:
                print(f"\n  {baseline}:")
                print(f"    Modularity improvement: {metrics.get('modularity_improvement', 0):.2f}%")
                print(f"    Our avg: {metrics.get('our_avg_modularity', 0):.4f}")
                print(f"    Their avg: {metrics.get('baseline_avg_modularity', 0):.4f}")
    else:
        print("\n⚠️  No baseline results found. Run baselines first for comparison.")

def generate_visualizations():
    """Generate publication-quality visualizations."""
    print("\n" + "="*80)
    print("STEP 3: Generating Visualizations")
    print("="*80)
    
    # Load results
    df = pd.read_csv('results/HybridLeiden_reddit_results.csv')
    
    # Create output directory
    os.makedirs('results/figures', exist_ok=True)
    
    # 1. Modularity over time
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['edges_processed'], df['modularity'], 'b-', linewidth=2, label='Final Modularity')
    ax.plot(df['edges_processed'], df['leiden_modularity'], 'r--', linewidth=2, label='Leiden Baseline')
    ax.axhline(y=0.68, color='g', linestyle=':', linewidth=2, label='Target (0.68)')
    ax.set_xlabel('Edges Processed', fontsize=12)
    ax.set_ylabel('Modularity', fontsize=12)
    ax.set_title('Modularity Over Time: Hybrid Leiden + Node2Vec', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/modularity_over_time.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: modularity_over_time.png")
    plt.close()
    
    # 2. Modularity improvement
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['edges_processed'], df['modularity_improvement'], 'g-', linewidth=2)
    ax.axhline(y=0, color='k', linestyle='-', linewidth=1, alpha=0.3)
    ax.set_xlabel('Edges Processed', fontsize=12)
    ax.set_ylabel('Modularity Improvement', fontsize=12)
    ax.set_title('Refinement Improvement Over Leiden Baseline', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/modularity_improvement.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: modularity_improvement.png")
    plt.close()
    
    # 3. Temporal stability
    if 'temporal_stability_ari' in df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(df['edges_processed'], df['temporal_stability_ari'], 'purple', linewidth=2)
        ax.axhline(y=0.6, color='r', linestyle='--', linewidth=2, label='Target (0.6)')
        ax.set_xlabel('Edges Processed', fontsize=12)
        ax.set_ylabel('Temporal Stability (ARI)', fontsize=12)
        ax.set_title('Community Stability Across Snapshots', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/figures/temporal_stability.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: temporal_stability.png")
        plt.close()
    
    # 4. Component timing breakdown
    if all(col in df.columns for col in ['leiden_time', 'embedding_time', 'refinement_time', 'smoothing_time']):
        fig, ax = plt.subplots(figsize=(10, 6))
        
        components = ['Leiden', 'Embeddings', 'Refinement', 'Smoothing']
        times = [
            df['leiden_time'].mean(),
            df['embedding_time'].mean(),
            df['refinement_time'].mean(),
            df['smoothing_time'].mean()
        ]
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        bars = ax.bar(components, times, color=colors, alpha=0.8)
        
        ax.set_ylabel('Average Time (seconds)', fontsize=12)
        ax.set_title('Component Processing Time Breakdown', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}s',
                   ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('results/figures/timing_breakdown.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: timing_breakdown.png")
        plt.close()
    
    # 5. Number of communities over time
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['edges_processed'], df['num_communities'], 'orange', linewidth=2)
    ax.set_xlabel('Edges Processed', fontsize=12)
    ax.set_ylabel('Number of Communities', fontsize=12)
    ax.set_title('Community Count Evolution', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/num_communities.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: num_communities.png")
    plt.close()
    
    print("\n✅ All visualizations generated!")

def generate_summary_statistics():
    """Generate summary statistics for publication."""
    print("\n" + "="*80)
    print("STEP 4: Generating Summary Statistics")
    print("="*80)
    
    df = pd.read_csv('results/HybridLeiden_reddit_results.csv')
    
    summary = {
        'Total Snapshots': len(df),
        'Average Modularity': df['modularity'].mean(),
        'Final Modularity': df['modularity'].iloc[-1],
        'Max Modularity': df['modularity'].max(),
        'Min Modularity': df['modularity'].min(),
        'Std Modularity': df['modularity'].std(),
        'Average Leiden Baseline': df['leiden_modularity'].mean(),
        'Average Improvement': df['modularity_improvement'].mean(),
        'Max Improvement': df['modularity_improvement'].max(),
        'Average Communities': df['num_communities'].mean(),
        'Average Boundary Nodes': df['num_boundary_nodes'].mean(),
        'Average Nodes Refined': df['num_nodes_refined'].mean(),
        'Average Processing Time': df['total_time'].mean(),
    }
    
    if 'temporal_stability_ari' in df.columns:
        summary['Average Temporal Stability (ARI)'] = df['temporal_stability_ari'].mean()
    
    # Print summary
    print("\n📊 Summary Statistics:")
    print("="*60)
    for key, value in summary.items():
        if 'Time' in key:
            print(f"  {key:.<45} {value:.2f}s")
        elif 'Modularity' in key or 'Improvement' in key or 'Stability' in key:
            print(f"  {key:.<45} {value:.4f}")
        elif isinstance(value, float):
            print(f"  {key:.<45} {value:.2f}")
        else:
            print(f"  {key:.<45} {value}")
    print("="*60)
    
    # Save to file
    with open('results/summary_statistics.txt', 'w') as f:
        f.write("HYBRID LEIDEN + NODE2VEC REFINEMENT\n")
        f.write("Summary Statistics\n")
        f.write("="*60 + "\n\n")
        for key, value in summary.items():
            if 'Time' in key:
                f.write(f"{key}: {value:.2f}s\n")
            elif 'Modularity' in key or 'Improvement' in key or 'Stability' in key:
                f.write(f"{key}: {value:.4f}\n")
            elif isinstance(value, float):
                f.write(f"{key}: {value:.2f}\n")
            else:
                f.write(f"{key}: {value}\n")
    
    print("\n✅ Summary statistics saved to: results/summary_statistics.txt")

def main():
    """Main execution."""
    print("\n" + "="*80)
    print("PUBLICATION RESULTS GENERATOR")
    print("Hybrid Leiden + Node2Vec Refinement Algorithm")
    print("="*80)
    
    # Step 1: Run full experiment
    run_full_experiment()
    
    # Step 2: Compare with baselines
    compare_baselines()
    
    # Step 3: Generate visualizations
    generate_visualizations()
    
    # Step 4: Generate summary statistics
    generate_summary_statistics()
    
    print("\n" + "="*80)
    print("✅ ALL PUBLICATION RESULTS GENERATED!")
    print("="*80)
    print("\nOutput files:")
    print("  📊 results/HybridLeiden_reddit_results.csv")
    print("  📊 results/HybridLeiden_metrics.json")
    print("  📊 results/summary_statistics.txt")
    print("  📈 results/figures/modularity_over_time.png")
    print("  📈 results/figures/modularity_improvement.png")
    print("  📈 results/figures/temporal_stability.png")
    print("  📈 results/figures/timing_breakdown.png")
    print("  📈 results/figures/num_communities.png")
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()
