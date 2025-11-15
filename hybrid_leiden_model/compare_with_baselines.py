"""
Compare Hybrid Leiden results with baseline methods.
"""
import pandas as pd
import numpy as np
import os

print("\n" + "="*80)
print("BASELINE COMPARISON ANALYSIS")
print("Hybrid Leiden + Node2Vec vs. Existing Methods")
print("="*80)

# Load baseline results
baselines = {}
baseline_files = {
    'Louvain': 'results/LouvainSnapshot_reddit_results.csv',
    'FastLPA': 'results/FastLPA_reddit_results.csv',
    'SlidingLouvain': 'results/SlidingWindowLouvain_reddit_results.csv',
    'DLPTD': 'results/DLPTD_reddit_results.csv',
    'EmbLSTM': 'results/EmbLSTM_reddit_results.csv'
}

print("\nLoading baseline results...")
for name, path in baseline_files.items():
    if os.path.exists(path):
        df = pd.read_csv(path)
        baselines[name] = df
        print(f"  ✓ {name}: {len(df)} snapshots")
    else:
        print(f"  ✗ {name}: Not found")

# Check if Hybrid Leiden results exist
hybrid_file = 'results/HybridLeiden_reddit_results.csv'
if os.path.exists(hybrid_file):
    hybrid_df = pd.read_csv(hybrid_file)
    print(f"  ✓ Hybrid Leiden: {len(hybrid_df)} snapshots")
    hybrid_complete = True
else:
    print(f"  ⏳ Hybrid Leiden: Still running...")
    hybrid_complete = False

print("\n" + "="*80)
print("MODULARITY COMPARISON")
print("="*80)

# Create comparison table
comparison_data = []

for name, df in baselines.items():
    if 'modularity' in df.columns:
        comparison_data.append({
            'Method': name,
            'Avg Modularity': df['modularity'].mean(),
            'Final Modularity': df['modularity'].iloc[-1],
            'Max Modularity': df['modularity'].max(),
            'Min Modularity': df['modularity'].min(),
            'Std Dev': df['modularity'].std(),
            'Snapshots': len(df)
        })

if hybrid_complete:
    comparison_data.append({
        'Method': 'Hybrid Leiden',
        'Avg Modularity': hybrid_df['modularity'].mean(),
        'Final Modularity': hybrid_df['modularity'].iloc[-1],
        'Max Modularity': hybrid_df['modularity'].max(),
        'Min Modularity': hybrid_df['modularity'].min(),
        'Std Dev': hybrid_df['modularity'].std(),
        'Snapshots': len(hybrid_df)
    })

# Sort by average modularity
comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.sort_values('Avg Modularity', ascending=False)

print("\n" + "-"*80)
print(f"{'Method':<20} {'Avg Q':>10} {'Final Q':>10} {'Max Q':>10} {'Min Q':>10} {'Std':>8}")
print("-"*80)

for _, row in comparison_df.iterrows():
    print(f"{row['Method']:<20} {row['Avg Modularity']:>10.4f} {row['Final Modularity']:>10.4f} "
          f"{row['Max Modularity']:>10.4f} {row['Min Modularity']:>10.4f} {row['Std Dev']:>8.4f}")

print("-"*80)

# Calculate improvements
if hybrid_complete and len(baselines) > 0:
    print("\n" + "="*80)
    print("IMPROVEMENT OVER BASELINES")
    print("="*80)
    
    hybrid_avg = hybrid_df['modularity'].mean()
    
    print(f"\nHybrid Leiden Average Modularity: {hybrid_avg:.4f}\n")
    print(f"{'Baseline':<20} {'Baseline Avg':>12} {'Improvement':>12} {'% Gain':>10}")
    print("-"*80)
    
    for name, df in baselines.items():
        if 'modularity' in df.columns:
            baseline_avg = df['modularity'].mean()
            improvement = hybrid_avg - baseline_avg
            pct_gain = (improvement / baseline_avg) * 100
            
            symbol = "✓" if improvement > 0 else "✗"
            print(f"{symbol} {name:<18} {baseline_avg:>12.4f} {improvement:>+12.4f} {pct_gain:>+9.2f}%")
    
    print("-"*80)

# Temporal stability comparison
print("\n" + "="*80)
print("TEMPORAL STABILITY (if available)")
print("="*80)

stability_data = []

for name, df in baselines.items():
    if 'temporal_consistency' in df.columns:
        stability_data.append({
            'Method': name,
            'Avg Stability': df['temporal_consistency'].mean()
        })

if hybrid_complete and 'temporal_stability_ari' in hybrid_df.columns:
    stability_data.append({
        'Method': 'Hybrid Leiden',
        'Avg Stability': hybrid_df['temporal_stability_ari'].mean()
    })

if stability_data:
    stability_df = pd.DataFrame(stability_data)
    stability_df = stability_df.sort_values('Avg Stability', ascending=False)
    
    print(f"\n{'Method':<20} {'Avg Stability (ARI)':>20}")
    print("-"*50)
    for _, row in stability_df.iterrows():
        print(f"{row['Method']:<20} {row['Avg Stability']:>20.4f}")
    print("-"*50)
else:
    print("\nNo temporal stability metrics available for comparison.")

# Number of communities comparison
print("\n" + "="*80)
print("NUMBER OF COMMUNITIES")
print("="*80)

communities_data = []

for name, df in baselines.items():
    if 'num_communities' in df.columns:
        communities_data.append({
            'Method': name,
            'Avg Communities': df['num_communities'].mean(),
            'Final Communities': df['num_communities'].iloc[-1]
        })

if hybrid_complete and 'num_communities' in hybrid_df.columns:
    communities_data.append({
        'Method': 'Hybrid Leiden',
        'Avg Communities': hybrid_df['num_communities'].mean(),
        'Final Communities': hybrid_df['num_communities'].iloc[-1]
    })

if communities_data:
    communities_df = pd.DataFrame(communities_data)
    
    print(f"\n{'Method':<20} {'Avg Communities':>16} {'Final Communities':>18}")
    print("-"*60)
    for _, row in communities_df.iterrows():
        print(f"{row['Method']:<20} {row['Avg Communities']:>16.1f} {row['Final Communities']:>18.0f}")
    print("-"*60)

# Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)

if hybrid_complete:
    best_method = comparison_df.iloc[0]['Method']
    best_modularity = comparison_df.iloc[0]['Avg Modularity']
    
    print(f"\n🏆 Best Method: {best_method}")
    print(f"   Average Modularity: {best_modularity:.4f}")
    
    if best_method == 'Hybrid Leiden':
        print("\n✅ Hybrid Leiden + Node2Vec achieves BEST performance!")
        print(f"   Exceeds target of 0.68: {'YES ✓' if best_modularity >= 0.68 else 'NO ✗'}")
    else:
        hybrid_rank = comparison_df[comparison_df['Method'] == 'Hybrid Leiden'].index[0] + 1
        print(f"\n   Hybrid Leiden ranks #{hybrid_rank} out of {len(comparison_df)} methods")
else:
    print("\n⏳ Hybrid Leiden experiment still running...")
    print("   Run this script again after completion for full comparison.")

print("\n" + "="*80 + "\n")
