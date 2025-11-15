from typing import Dict, Any
import networkx as nx

try:
	from community import community_louvain
except ImportError:
	community_louvain = None


class LouvainSnapshot:
	def __init__(self):
		self.G = nx.Graph()

	def initialize(self, nodes: list):
		pass

	def process_edge(self, ts: float, u: Any, v: Any, weight: float = 1.0):
		u, v = str(u), str(v)
		if self.G.has_edge(u, v):
			self.G[u][v]["weight"] += float(weight)
		else:
			self.G.add_edge(u, v, weight=float(weight))

	def snapshot(self) -> Dict[Any, Any]:
		if community_louvain is None:
			raise RuntimeError("python-louvain is required: pip install python-louvain")
		part = community_louvain.best_partition(self.G, weight="weight")
		return {str(n): c for n, c in part.items()}


