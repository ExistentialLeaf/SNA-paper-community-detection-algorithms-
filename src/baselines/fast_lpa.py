from collections import defaultdict
from typing import Dict, Any


class FastLPA:
	def __init__(self):
		self.adj: Dict[Any, Dict[Any, float]] = defaultdict(lambda: defaultdict(float))
		self.label: Dict[Any, Any] = {}
		self.nodes = set()

	def initialize(self, nodes: list):
		for n in nodes:
			self.nodes.add(n)
			self.label[n] = n

	def _ensure(self, n):
		if n not in self.nodes:
			self.nodes.add(n)
			self.label[n] = n

	def process_edge(self, ts: float, u: Any, v: Any, weight: float = 1.0):
		self._ensure(u)
		self._ensure(v)
		self.adj[u][v] += weight
		self.adj[v][u] += weight
		self._update(u)
		self._update(v)

	def _update(self, n):
		votes: Dict[Any, float] = defaultdict(float)
		for nb, w in self.adj[n].items():
			votes[self.label[nb]] += w
		if not votes:
			return
		best_label = self.label[n]
		best_score = -1.0
		for lab, s in votes.items():
			if s > best_score or (s == best_score and str(lab) < str(best_label)):
				best_label = lab
				best_score = s
		self.label[n] = best_label

	def snapshot(self) -> Dict[Any, Any]:
		return self.label.copy()


