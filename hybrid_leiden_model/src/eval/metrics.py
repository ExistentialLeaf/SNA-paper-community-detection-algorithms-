from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict
import networkx as nx
import numpy as np
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score
from networkx.algorithms.community.quality import modularity as nx_modularity
import pandas as pd


def calculate_nmi(true_labels: Dict[Any, Any], predicted: Dict[Any, Any]) -> float:
	common = set(true_labels.keys()) & set(predicted.keys())
	if not common:
		return 0.0
	nodes = sorted(common)
	yt = np.array([true_labels[n] for n in nodes])
	yp = np.array([predicted[n] for n in nodes])
	return nmi(yt, yp, average_method="arithmetic")


def calculate_modularity(G: nx.Graph, partition: Dict[Any, Any]) -> float:
    if G.number_of_edges() == 0:
        return 0.0
    # Build communities list from node->label mapping
    comms = defaultdict(list)
    for n, c in partition.items():
        if n in G:
            comms[c].append(n)
    if not comms:
        return 0.0
    communities = [set(nodes) for nodes in comms.values()]
    # Use standard NetworkX modularity with edge weight if present
    try:
        return nx_modularity(G, communities, weight="weight")
    except Exception:
        # Fallback to unweighted if needed
        return nx_modularity(G, communities)


def calculate_ari(true_labels: Dict[Any, Any], predicted: Dict[Any, Any]) -> float:
    """Calculate Adjusted Rand Index between two partitions."""
    common = set(true_labels.keys()) & set(predicted.keys())
    if not common:
        return 0.0
    
    nodes = sorted(common)
    yt = np.array([true_labels[n] for n in nodes])
    yp = np.array([predicted[n] for n in nodes])
    
    return adjusted_rand_score(yt, yp)


def calculate_temporal_stability(current_partition: Dict[Any, Any], 
                               prev_partition: Dict[Any, Any],
                               method: str = "ari") -> float:
    """Calculate temporal stability between consecutive partitions."""
    if method == "ari":
        return calculate_ari(prev_partition, current_partition)
    elif method == "nmi":
        return calculate_nmi(prev_partition, current_partition)
    else:
        # Simple overlap measure
        common = set(current_partition.keys()) & set(prev_partition.keys())
        if not common:
            return 0.0
        
        agreements = sum(1 for n in common if current_partition[n] == prev_partition[n])
        return agreements / len(common)


def calculate_community_quality_metrics(G: nx.Graph, partition: Dict[Any, Any]) -> Dict[str, float]:
    """Calculate comprehensive community quality metrics."""
    
    metrics = {}
    
    # Basic metrics
    metrics['modularity'] = calculate_modularity(G, partition)
    metrics['num_communities'] = len(set(partition.values())) if partition else 0
    
    if G.number_of_nodes() == 0 or not partition:
        return {k: 0.0 for k in ['modularity', 'num_communities', 'coverage', 'performance', 
                                'conductance', 'internal_density', 'cut_ratio']}
    
    # Build community structure
    communities = defaultdict(list)
    for node, comm in partition.items():
        if node in G:
            communities[comm].append(node)
    
    if not communities:
        return {k: 0.0 for k in metrics.keys()}
    
    # Coverage: fraction of edges within communities
    total_edges = G.number_of_edges()
    internal_edges = 0
    
    for comm_nodes in communities.values():
        subgraph = G.subgraph(comm_nodes)
        internal_edges += subgraph.number_of_edges()
    
    metrics['coverage'] = internal_edges / max(1, total_edges)
    
    # Performance: (internal edges + non-edges between communities) / total possible edges
    n = G.number_of_nodes()
    total_possible = n * (n - 1) // 2
    external_edges = total_edges - internal_edges
    
    # Non-edges between different communities
    non_edges_between = 0
    for i, comm1 in enumerate(communities.values()):
        for comm2 in list(communities.values())[i+1:]:
            possible_between = len(comm1) * len(comm2)
            actual_between = 0
            for n1 in comm1:
                for n2 in comm2:
                    if G.has_edge(n1, n2):
                        actual_between += 1
            non_edges_between += possible_between - actual_between
    
    metrics['performance'] = (internal_edges + non_edges_between) / max(1, total_possible)
    
    # Average conductance
    conductances = []
    for comm_nodes in communities.values():
        if len(comm_nodes) > 1:
            conductance = calculate_conductance(G, comm_nodes)
            conductances.append(conductance)
    
    metrics['conductance'] = np.mean(conductances) if conductances else 0.0
    
    # Average internal density
    densities = []
    for comm_nodes in communities.values():
        if len(comm_nodes) > 1:
            subgraph = G.subgraph(comm_nodes)
            density = nx.density(subgraph)
            densities.append(density)
    
    metrics['internal_density'] = np.mean(densities) if densities else 0.0
    
    # Cut ratio
    cut_edges = total_edges - internal_edges
    max_cut = sum(len(comm) * (n - len(comm)) for comm in communities.values()) // 2
    metrics['cut_ratio'] = cut_edges / max(1, max_cut)
    
    return metrics


def calculate_conductance(G: nx.Graph, community: List[Any]) -> float:
    """Calculate conductance of a community."""
    
    if len(community) <= 1:
        return 0.0
    
    # Edges within community
    subgraph = G.subgraph(community)
    internal_edges = subgraph.number_of_edges()
    
    # Edges crossing community boundary
    boundary_edges = 0
    for node in community:
        for neighbor in G.neighbors(node):
            if neighbor not in community:
                boundary_edges += 1
    
    # Total degree of community
    total_degree = sum(G.degree(node) for node in community)
    
    # Conductance = boundary_edges / min(total_degree, 2*m - total_degree)
    # where m is total number of edges in graph
    m = G.number_of_edges()
    denominator = min(total_degree, 2 * m - total_degree)
    
    return boundary_edges / max(1, denominator)


def calculate_prediction_accuracy_metrics(predictions: Dict[str, int],
                                        ground_truth: Dict[str, int],
                                        confidence_scores: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Calculate prediction accuracy metrics."""
    
    metrics = {}
    
    # Basic accuracy metrics
    metrics['nmi'] = calculate_nmi(ground_truth, predictions)
    metrics['ari'] = calculate_ari(ground_truth, predictions)
    
    # Node-level accuracy
    common_nodes = set(predictions.keys()) & set(ground_truth.keys())
    if common_nodes:
        correct = sum(1 for n in common_nodes if predictions[n] == ground_truth[n])
        metrics['node_accuracy'] = correct / len(common_nodes)
    else:
        metrics['node_accuracy'] = 0.0
    
    # Confidence-weighted accuracy
    if confidence_scores:
        weighted_correct = 0.0
        total_confidence = 0.0
        
        for node in common_nodes:
            if node in confidence_scores:
                conf = confidence_scores[node]
                if predictions[node] == ground_truth[node]:
                    weighted_correct += conf
                total_confidence += conf
        
        metrics['confidence_weighted_accuracy'] = weighted_correct / max(1e-8, total_confidence)
    else:
        metrics['confidence_weighted_accuracy'] = metrics['node_accuracy']
    
    return metrics


def calculate_ensemble_performance_metrics(ensemble_predictions: Dict[str, int],
                                         component_predictions: Dict[str, Dict[str, int]],
                                         component_confidences: Dict[str, float],
                                         ground_truth: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Calculate ensemble-specific performance metrics."""
    
    metrics = {
        'component_agreement': {},
        'ensemble_vs_components': {},
        'confidence_analysis': {}
    }
    
    # Agreement between components
    component_names = list(component_predictions.keys())
    for i, comp1 in enumerate(component_names):
        for comp2 in component_names[i+1:]:
            pred1 = component_predictions[comp1]
            pred2 = component_predictions[comp2]
            agreement = calculate_ari(pred1, pred2)
            metrics['component_agreement'][f"{comp1}_vs_{comp2}"] = agreement
    
    # Ensemble vs individual components
    for comp_name, comp_pred in component_predictions.items():
        agreement = calculate_ari(ensemble_predictions, comp_pred)
        metrics['ensemble_vs_components'][comp_name] = agreement
    
    # Confidence analysis
    metrics['confidence_analysis'] = {
        'mean_confidence': np.mean(list(component_confidences.values())),
        'std_confidence': np.std(list(component_confidences.values())),
        'min_confidence': min(component_confidences.values()) if component_confidences else 0.0,
        'max_confidence': max(component_confidences.values()) if component_confidences else 0.0
    }
    
    # If ground truth available, calculate accuracy for each component
    if ground_truth:
        metrics['component_accuracy'] = {}
        for comp_name, comp_pred in component_predictions.items():
            acc_metrics = calculate_prediction_accuracy_metrics(comp_pred, ground_truth)
            metrics['component_accuracy'][comp_name] = acc_metrics
        
        # Ensemble accuracy
        ensemble_acc = calculate_prediction_accuracy_metrics(ensemble_predictions, ground_truth)
        metrics['ensemble_accuracy'] = ensemble_acc
    
    return metrics


def compare_with_baselines(results_file: str, baseline_files: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    """Compare results with baseline methods."""
    
    try:
        # Load our results
        our_results = pd.read_csv(results_file)
        
        comparisons = {}
        
        for baseline_name, baseline_file in baseline_files.items():
            try:
                baseline_results = pd.read_csv(baseline_file)
                
                comparison = {}
                
                # Compare modularity scores
                if 'modularity' in our_results.columns and 'modularity' in baseline_results.columns:
                    our_mod = our_results['modularity'].mean()
                    baseline_mod = baseline_results['modularity'].mean()
                    
                    comparison['modularity_improvement'] = ((our_mod - baseline_mod) / baseline_mod * 100) if baseline_mod > 0 else 0.0
                    comparison['our_avg_modularity'] = our_mod
                    comparison['baseline_avg_modularity'] = baseline_mod
                
                # Compare final performance
                if len(our_results) > 0 and len(baseline_results) > 0:
                    our_final = our_results['modularity'].iloc[-1] if 'modularity' in our_results.columns else 0.0
                    baseline_final = baseline_results['modularity'].iloc[-1] if 'modularity' in baseline_results.columns else 0.0
                    
                    comparison['final_modularity_improvement'] = ((our_final - baseline_final) / baseline_final * 100) if baseline_final > 0 else 0.0
                    comparison['our_final_modularity'] = our_final
                    comparison['baseline_final_modularity'] = baseline_final
                
                # Compare number of communities
                if 'num_communities' in our_results.columns and 'num_communities' in baseline_results.columns:
                    our_communities = our_results['num_communities'].mean()
                    baseline_communities = baseline_results['num_communities'].mean()
                    
                    comparison['avg_num_communities_diff'] = our_communities - baseline_communities
                    comparison['our_avg_communities'] = our_communities
                    comparison['baseline_avg_communities'] = baseline_communities
                
                comparisons[baseline_name] = comparison
                
            except Exception as e:
                print(f"Could not compare with {baseline_name}: {e}")
                comparisons[baseline_name] = {'error': str(e)}
        
        return comparisons
        
    except Exception as e:
        print(f"Error in baseline comparison: {e}")
        return {}


def generate_performance_report(results_file: str, 
                              summary_file: Optional[str] = None,
                              baseline_files: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Generate comprehensive performance report."""
    
    report = {
        'timestamp': pd.Timestamp.now().isoformat(),
        'results_file': results_file,
        'basic_metrics': {},
        'temporal_analysis': {},
        'baseline_comparison': {},
        'summary': {}
    }
    
    try:
        # Load results
        results_df = pd.read_csv(results_file)
        
        if len(results_df) == 0:
            return report
        
        # Basic performance metrics
        if 'modularity' in results_df.columns:
            report['basic_metrics']['modularity'] = {
                'final': results_df['modularity'].iloc[-1],
                'mean': results_df['modularity'].mean(),
                'std': results_df['modularity'].std(),
                'min': results_df['modularity'].min(),
                'max': results_df['modularity'].max(),
                'trend': results_df['modularity'].iloc[-5:].mean() - results_df['modularity'].iloc[:5].mean() if len(results_df) >= 10 else 0.0
            }
        
        # Temporal consistency analysis
        if 'temporal_consistency' in results_df.columns:
            report['temporal_analysis']['consistency'] = {
                'mean': results_df['temporal_consistency'].mean(),
                'std': results_df['temporal_consistency'].std(),
                'trend': results_df['temporal_consistency'].iloc[-5:].mean() - results_df['temporal_consistency'].iloc[:5].mean() if len(results_df) >= 10 else 0.0
            }
        
        # Ensemble confidence analysis
        if 'ensemble_confidence' in results_df.columns:
            report['temporal_analysis']['confidence'] = {
                'mean': results_df['ensemble_confidence'].mean(),
                'std': results_df['ensemble_confidence'].std(),
                'min': results_df['ensemble_confidence'].min(),
                'max': results_df['ensemble_confidence'].max()
            }
        
        # Baseline comparison
        if baseline_files:
            report['baseline_comparison'] = compare_with_baselines(results_file, baseline_files)
        
        # Load summary if available
        if summary_file and os.path.exists(summary_file):
            import json
            with open(summary_file, 'r') as f:
                summary_data = json.load(f)
            report['summary'] = summary_data
        
        # Overall assessment
        final_modularity = report['basic_metrics'].get('modularity', {}).get('final', 0.0)
        avg_modularity = report['basic_metrics'].get('modularity', {}).get('mean', 0.0)
        
        report['overall_assessment'] = {
            'performance_level': 'excellent' if avg_modularity >= 0.68 else 'good' if avg_modularity >= 0.60 else 'moderate' if avg_modularity >= 0.50 else 'poor',
            'target_achieved': avg_modularity >= 0.68,  # Target from requirements
            'stability': 'high' if report['temporal_analysis'].get('consistency', {}).get('mean', 0) >= 0.7 else 'moderate' if report['temporal_analysis'].get('consistency', {}).get('mean', 0) >= 0.5 else 'low'
        }
        
    except Exception as e:
        report['error'] = str(e)
    
    return report


