import networkx as nx
from collections import deque, defaultdict
from typing import Dict, Any, Tuple

try:
	from community import community_louvain
except ImportError:
	community_louvain = None


class SlidingWindowLouvain:
	"""
	Maintains a weighted graph over a sliding time window (seconds),
	and runs Louvain at snapshot() on the in-window graph.
	"""

	def __init__(self, window_seconds: float):
		self.G = nx.Graph()
		self.window_seconds = float(window_seconds)
		self.edge_buffer = deque()  # holds (ts, u, v, w)
		self.edge_weight = defaultdict(float)  # key: (u,v) with u<v
		self.current_ts = 0.0

	def initialize(self, nodes: list):
		pass

	def _edge_key(self, u: Any, v: Any) -> Tuple[str, str]:
		u, v = str(u), str(v)
		return (u, v) if u <= v else (v, u)

	def _expire_old(self, ts: float):
		limit = ts - self.window_seconds
		while self.edge_buffer and self.edge_buffer[0][0] < limit:
			old_ts, ou, ov, ow = self.edge_buffer.popleft()
			key = self._edge_key(ou, ov)
			self.edge_weight[key] -= ow
			if self.edge_weight[key] <= 0.0:
				# remove from graph
				u, v = key
				if self.G.has_edge(u, v):
					self.G.remove_edge(u, v)
				self.edge_weight.pop(key, None)
			else:
				# update weight
				u, v = key
				if self.G.has_edge(u, v):
					self.G[u][v]["weight"] = self.edge_weight[key]

	def process_edge(self, ts: float, u: Any, v: Any, weight: float = 1.0):
		self.current_ts = ts
		self._expire_old(ts)
		key = self._edge_key(u, v)
		self.edge_buffer.append((ts, u, v, float(weight)))
		self.edge_weight[key] += float(weight)
		u_s, v_s = key
		if self.G.has_edge(u_s, v_s):
			self.G[u_s][v_s]["weight"] = self.edge_weight[key]
		else:
			self.G.add_edge(u_s, v_s, weight=self.edge_weight[key])

	def snapshot(self) -> Dict[Any, Any]:
		if community_louvain is None:
			raise RuntimeError("python-louvain is required: pip install python-louvain")
		part = community_louvain.best_partition(self.G, weight="weight")
		return {str(n): c for n, c in part.items()}


