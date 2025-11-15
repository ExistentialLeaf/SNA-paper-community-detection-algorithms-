import os
import yaml
import pandas as pd
import networkx as nx

from .dlptd.model import DLPTD
from .stream_simulator import simulate_stream, DEFAULT_STREAM_FILE
from .eval.metrics import calculate_modularity


SRC_DIR = os.path.dirname(__file__)
CONFIG_PATH = os.path.join(SRC_DIR, "..", "configs", "dlptd_default.yaml")
RESULTS_DIR = os.path.join(SRC_DIR, "..", "results")


class GraphSnapshot:
	def __init__(self):
		self.G = nx.Graph()
		self.edges_processed = 0

	def add_edge(self, u, v, w):
		u, v = str(u), str(v)
		if self.G.has_edge(u, v):
			self.G[u][v]["weight"] += w
		else:
			self.G.add_edge(u, v, weight=w)
		self.edges_processed += 1


def run_experiment(algorithm_instance, stream_path, config):
	print(f"\n--- Running {algorithm_instance.__class__.__name__} ---")
	df_stream = pd.read_csv(stream_path)
	all_nodes = list(set(df_stream["src"]) | set(df_stream["dst"]))
	algorithm_instance.initialize(all_nodes)
	graph_state = GraphSnapshot()
	results = []

	def snapshot_callback(ts, edges_processed):
		partition = algorithm_instance.snapshot()
		Q = calculate_modularity(graph_state.G, partition)
		num_comms = len(set(partition.values())) if partition else 0
		results.append({"ts": ts, "edges_processed": edges_processed, "modularity": Q, "num_communities": num_comms})
		print(f"Snapshot t={ts} | Edges={edges_processed} | Q={Q:.4f}")

	def update_callback(ts, u, v, w):
		algorithm_instance.process_edge(ts, u, v, w)
		graph_state.add_edge(u, v, w)
		if (graph_state.edges_processed % config["snapshot_interval_edges"] == 0 or
			graph_state.edges_processed == len(df_stream)):
			snapshot_callback(ts, graph_state.edges_processed)

	simulate_stream(stream_path, update_callback, batch_size=config["batch_size"])

	os.makedirs(RESULTS_DIR, exist_ok=True)
	out = os.path.join(RESULTS_DIR, f"{algorithm_instance.__class__.__name__}_reddit_results.csv")
	pd.DataFrame(results).to_csv(out, index=False)
	print(f"Results saved: {out}")


if __name__ == "__main__":
	os.makedirs(RESULTS_DIR, exist_ok=True)
	with open(CONFIG_PATH, "r") as f:
		config = yaml.safe_load(f)
	alg = DLPTD(config)
	run_experiment(alg, DEFAULT_STREAM_FILE, config)


