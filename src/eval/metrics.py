from typing import Dict, Any
from collections import defaultdict
import networkx as nx
import numpy as np
from sklearn.metrics import normalized_mutual_info_score as nmi
from networkx.algorithms.community.quality import modularity as nx_modularity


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


