"""
Run full Hybrid Leiden + Node2Vec experiment on Reddit data.

This script runs the complete algorithm on the Reddit hyperlinks dataset
and generates publication-ready results.
"""
import sys
sys.path.insert(0, 'src')

from src.run_hybrid_leiden import main

if __name__ == "__main__":
    print("\n" + "="*80)
    print("HYBRID LEIDEN + NODE2VEC REFINEMENT")
    print("Full Reddit Hyperlinks Experiment")
    print("="*80)
    print("\nThis will process the complete Reddit dataset.")
    print("Expected runtime: 30-60 minutes depending on hardware.")
    print("\nResults will be saved to:")
    print("  - results/HybridLeiden_reddit_results.csv")
    print("  - results/HybridLeiden_metrics.json")
    print("\n" + "="*80 + "\n")
    
    # Run main
    main()
