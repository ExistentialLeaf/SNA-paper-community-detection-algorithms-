import math
from collections import defaultdict
from typing import Dict, Any


class BaseStreamDetector:
	def initialize(self, nodes: list):
		raise NotImplementedError

	def process_edge(self, ts: float, u: Any, v: Any, weight: float = 1.0):
		raise NotImplementedError

	def snapshot(self) -> Dict[Any, Any]:
		raise NotImplementedError


class DLPTD(BaseStreamDetector):
	def __init__(self, config: Dict[str, Any]):
		self.config = config
		self.lambda_decay = float(config.get("lambda", 1.0e-8))
		self.alpha_retention = float(config.get("alpha", 0.8))
		self.beta_propagate = float(config.get("beta", 0.2))
		self.k_top_labels = int(config.get("k_top_labels", 5))
		self.prune_threshold = float(config.get("prune_threshold", 0.01))
		self.merge_delta = float(config.get("merge_delta", 0.85))
		self.window_T_seconds = float(config.get("window_T_seconds", 0.0))

		self.label_beliefs: Dict[Any, Dict[Any, float]] = defaultdict(dict)
		self.community_assignment: Dict[Any, Any] = {}
		self.node_last_seen_ts: Dict[Any, float] = {}
		self.current_ts: float = 0.0
		self.nodes_seen: set = set()
		# Streaming stats and structures
		self.deg_out: Dict[Any, int] = defaultdict(int)
		self.deg_in: Dict[Any, int] = defaultdict(int)
		self.edges_processed: int = 0
		self.frozen_until_edge: Dict[Any, int] = defaultdict(int)
		self.freeze_threshold: float = float(config.get("freeze_threshold", 0.95))
		self.freeze_span_edges: int = int(config.get("freeze_span_edges", 2000))
		self.backflow_scale: float = float(config.get("backflow_scale", 0.2))
		self.merge_adapt_coeff: float = float(config.get("merge_adapt_coeff", 0.1))
		self.sim_ema: float = 0.0
		self.sim_var_ema: float = 0.0
		self.sim_ema_beta: float = 0.01
		# Triadic closure support
		from collections import deque
		self.recent_neighbors = defaultdict(lambda: deque(maxlen=int(config.get("triadic_recent_k", 10))))
		self.triadic_theta: float = float(config.get("triadic_theta", 0.8))
		self.triadic_gamma: float = float(config.get("triadic_gamma", 1.2))

	def _init_node(self, node):
		if node not in self.label_beliefs:
			self.label_beliefs[node] = {node: 1.0}
			self.community_assignment[node] = node
		if node not in self.nodes_seen:
			self.node_last_seen_ts[node] = self.current_ts
			self.nodes_seen.add(node)

	def initialize(self, nodes: list):
		self.current_ts = 0.0
		for node in nodes:
			self.nodes_seen.add(node)

	def _normalize(self, beliefs: Dict[Any, float]) -> Dict[Any, float]:
		total = sum(beliefs.values())
		if total > 1.0e-12:
			return {k: v / total for k, v in beliefs.items()}
		return beliefs

	def _propagate_and_update(self, sender, receiver, edge_weight, degree_norm=True, reinforce_triadic=True):
		Bu = self._normalize(self.label_beliefs[sender])
		message = {}
		for label, score in Bu.items():
			base = score * self.beta_propagate * edge_weight
			# Degree normalization (avoid hub dominance)
			if degree_norm:
				base = base / max(1, self.deg_out.get(sender, 1))
			val = base
			if val >= self.prune_threshold:
				message[label] = val

		# Triadic closure reinforcement: if u and v share a recent neighbor w
		if reinforce_triadic and self.recent_neighbors[sender] and self.recent_neighbors[receiver]:
			shared = set(self.recent_neighbors[sender]) & set(self.recent_neighbors[receiver])
			boost = False
			for w in list(shared)[:2]:  # check up to 2 candidates for speed
				suw = self._cosine(self.label_beliefs[sender], self.label_beliefs.get(w, {}))
				svw = self._cosine(self.label_beliefs[receiver], self.label_beliefs.get(w, {}))
				if suw >= self.triadic_theta and svw >= self.triadic_theta:
					boost = True
					break
			if boost:
				for k in list(message.keys()):
					message[k] *= self.triadic_gamma

		Bv = self.label_beliefs.get(receiver, {})
		new_beliefs = {}
		labels = set(Bv.keys()) | set(message.keys())

		time_diff = self.current_ts - self.node_last_seen_ts.get(receiver, self.current_ts)
		# Sliding window: if receiver not updated within window, forget retained mass
		if self.window_T_seconds > 0.0 and time_diff > self.window_T_seconds:
			decay = 0.0
		else:
			decay = math.exp(-self.lambda_decay * time_diff)

		for label in labels:
			ret = self.alpha_retention * Bv.get(label, 0.0) * decay
			inc = message.get(label, 0.0)
			val = ret + inc
			if val >= self.prune_threshold:
				new_beliefs[label] = val

		new_beliefs = self._normalize(new_beliefs)
		# keep top-k
		sorted_items = sorted(new_beliefs.items(), key=lambda x: x[1], reverse=True)
		self.label_beliefs[receiver] = dict(sorted_items[: self.k_top_labels])

		if self.label_beliefs[receiver]:
			strongest, _ = next(iter(self.label_beliefs[receiver].items()))
			self.community_assignment[receiver] = strongest
		else:
			self._init_node(receiver)

		self.node_last_seen_ts[receiver] = self.current_ts

	def _cosine(self, a: Dict[Any, float], b: Dict[Any, float]) -> float:
		if not a or not b:
			return 0.0
		dot = 0.0
		norm_a = 0.0
		norm_b = 0.0
		for k, v in a.items():
			norm_a += v * v
			if k in b:
				dot += v * b[k]
		for v in b.values():
			norm_b += v * v
		if norm_a <= 0.0 or norm_b <= 0.0:
			return 0.0
		return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))

	def process_edge(self, ts: float, u: Any, v: Any, weight: float = 1.0):
		self.current_ts = ts
		self._init_node(u)
		self._init_node(v)
		# Skip update if receiver frozen
		if self.edges_processed >= self.frozen_until_edge.get(v, -1):
			self._propagate_and_update(u, v, weight)
		if self.edges_processed >= self.frozen_until_edge.get(u, -1):
			# Backflow scaled (directed propagation preference)
			self._propagate_and_update(v, u, weight * self.backflow_scale)
		# Degree stats
		self.deg_out[u] += 1
		self.deg_in[v] += 1
		# Maintain recent neighbors for triadic closure
		self.recent_neighbors[u].append(v)
		self.recent_neighbors[v].append(u)
		# Hard merge based on cosine similarity of beliefs
		sim = self._cosine(self.label_beliefs[u], self.label_beliefs[v])
		# Update global similarity EMA/variance (for adaptive threshold)
		# Simple exponential moving estimates
		b = self.sim_ema_beta
		prev_ema = self.sim_ema
		self.sim_ema = (1 - b) * self.sim_ema + b * sim
		self.sim_var_ema = (1 - b) * self.sim_var_ema + b * (sim - prev_ema) * (sim - self.sim_ema)
		merge_thresh = self.merge_delta + self.merge_adapt_coeff * max(0.0, math.sqrt(max(0.0, self.sim_var_ema)))
		if sim >= merge_thresh:
			# Choose a stable common label: the highest belief label across combined
			combined = {}
			for d in (self.label_beliefs[u], self.label_beliefs[v]):
				for k, val in d.items():
					combined[k] = combined.get(k, 0.0) + val
			if combined:
				best_label = max(combined.items(), key=lambda x: x[1])[0]
				# Apply hard merge (stabilizes partition and improves modularity)
				self.label_beliefs[u] = {best_label: 1.0}
				self.label_beliefs[v] = {best_label: 1.0}
				self.community_assignment[u] = best_label
				self.community_assignment[v] = best_label
				# Freeze confident nodes briefly to reduce churn
				self.frozen_until_edge[u] = self.edges_processed + self.freeze_span_edges
				self.frozen_until_edge[v] = self.edges_processed + self.freeze_span_edges
		# Confidence freezing without merge
		for n in (u, v):
			beliefs = self.label_beliefs[n]
			if beliefs:
				mx = max(beliefs.values())
				if mx >= self.freeze_threshold and self.edges_processed >= self.frozen_until_edge.get(n, -1):
					self.frozen_until_edge[n] = self.edges_processed + self.freeze_span_edges

		self.edges_processed += 1

	def snapshot(self) -> Dict[Any, Any]:
		return self.community_assignment.copy()


