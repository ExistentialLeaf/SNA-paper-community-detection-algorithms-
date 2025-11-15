import os
import yaml
import pandas as pd
import networkx as nx

from .baselines.louvain_snapshot import LouvainSnapshot
from .baselines.fast_lpa import FastLPA
from .baselines.sliding_louvain import SlidingWindowLouvain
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


def run_louvain(stream_path: str, config):
	print("\n--- Running Louvain Snapshot Baseline ---")
	df_stream = pd.read_csv(stream_path)
	all_nodes = list(set(df_stream["src"]) | set(df_stream["dst"]))
	alg = LouvainSnapshot()
	alg.initialize(all_nodes)
	graph_state = GraphSnapshot()
	results = []

	def snapshot_callback(ts, edges):
		part = alg.snapshot()
		Q = calculate_modularity(graph_state.G, part)
		num_comms = len(set(part.values())) if part else 0
		results.append({"ts": ts, "edges_processed": edges, "modularity": Q, "num_communities": num_comms})
		print(f"Snapshot t={ts} | Edges={edges} | Q={Q:.4f}")

	def update_callback(ts, u, v, w):
		alg.process_edge(ts, u, v, w)
		graph_state.add_edge(u, v, w)
		if (graph_state.edges_processed % config["snapshot_interval_edges"] == 0 or
			graph_state.edges_processed == len(df_stream)):
			snapshot_callback(ts, graph_state.edges_processed)

	simulate_stream(stream_path, update_callback, batch_size=config["batch_size"])

	os.makedirs(RESULTS_DIR, exist_ok=True)
	out = os.path.join(RESULTS_DIR, "LouvainSnapshot_reddit_results.csv")
	pd.DataFrame(results).to_csv(out, index=False)
	print(f"Results saved: {out}")


def run_fastlpa(stream_path: str, config):
	print("\n--- Running FastLPA Baseline ---")
	df_stream = pd.read_csv(stream_path)
	all_nodes = list(set(df_stream["src"]) | set(df_stream["dst"]))
	alg = FastLPA()
	alg.initialize(all_nodes)
	G = nx.Graph()
	results = []

	def snapshot_callback(ts, edges):
		part = alg.snapshot()
		Q = calculate_modularity(G, part)
		num_comms = len(set(part.values())) if part else 0
		results.append({"ts": ts, "edges_processed": edges, "modularity": Q, "num_communities": num_comms})
		print(f"Snapshot t={ts} | Edges={edges} | Q={Q:.4f}")

	processed = 0

	def update_callback(ts, u, v, w):
		nonlocal processed
		alg.process_edge(ts, u, v, w)
		u, v = str(u), str(v)
		if G.has_edge(u, v):
			G[u][v]["weight"] += w
		else:
			G.add_edge(u, v, weight=w)
		processed += 1
		if (processed % config["snapshot_interval_edges"] == 0 or processed == len(df_stream)):
			snapshot_callback(ts, processed)

	simulate_stream(stream_path, update_callback, batch_size=config["batch_size"])

	os.makedirs(RESULTS_DIR, exist_ok=True)
	out = os.path.join(RESULTS_DIR, "FastLPA_reddit_results.csv")
	pd.DataFrame(results).to_csv(out, index=False)
	print(f"Results saved: {out}")


def run_sliding_louvain(stream_path: str, config):
	print("\n--- Running Sliding-Window Louvain Baseline ---")
	df_stream = pd.read_csv(stream_path)
	all_nodes = list(set(df_stream["src"]) | set(df_stream["dst"]))
	window_seconds = float(config.get("window_T_seconds", 7_776_000))
	alg = SlidingWindowLouvain(window_seconds=window_seconds)
	alg.initialize(all_nodes)
	G = alg.G  # underlying in-window graph
	results = []

	def snapshot_callback(ts, edges):
		part = alg.snapshot()
		Q = calculate_modularity(G, part)
		num_comms = len(set(part.values())) if part else 0
		results.append({"ts": ts, "edges_processed": edges, "modularity": Q, "num_communities": num_comms})
		print(f"Snapshot t={ts} | Edges={edges} | Q={Q:.4f}")

	processed = 0

	def update_callback(ts, u, v, w):
		nonlocal processed
		alg.process_edge(ts, u, v, w)
		processed += 1
		if (processed % config["snapshot_interval_edges"] == 0 or processed == len(df_stream)):
			snapshot_callback(ts, processed)

	simulate_stream(stream_path, update_callback, batch_size=config["batch_size"])

	os.makedirs(RESULTS_DIR, exist_ok=True)
	out = os.path.join(RESULTS_DIR, "SlidingWindowLouvain_reddit_results.csv")
	pd.DataFrame(results).to_csv(out, index=False)
	print(f"Results saved: {out}")


if __name__ == "__main__":
	with open(CONFIG_PATH, "r") as f:
		config = yaml.safe_load(f)
	run_louvain(DEFAULT_STREAM_FILE, config)
	run_fastlpa(DEFAULT_STREAM_FILE, config)
	run_sliding_louvain(DEFAULT_STREAM_FILE, config)


