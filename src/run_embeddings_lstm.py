import os
import yaml
import pandas as pd
import networkx as nx
import torch
from sklearn.cluster import KMeans

from .stream_simulator import simulate_stream, DEFAULT_STREAM_FILE
from .eval.metrics import calculate_modularity
from .embeddings.node2vec import generate_node2vec_embeddings, warm_start_node2vec, save_embeddings_csv, load_embeddings_csv
from .predictor.lstm import SeqLSTM, build_sequences


SRC_DIR = os.path.dirname(__file__)
CONFIG_PATH = os.path.join(SRC_DIR, "..", "configs", "dlptd_default.yaml")
RESULTS_DIR = os.path.join(SRC_DIR, "..", "results")


def run_embedding_lstm(stream_path: str, window_seconds: float = 7_776_000, snapshot_interval_edges: int = 10_000, num_clusters: int = 100, seq_len: int = 4, emb_dim: int = 64, clustering_method: str = "kmeans"):
	print("\n--- Running Embedding + LSTM pipeline ---")
	df_stream = pd.read_csv(stream_path)
	G = nx.Graph()
	results = []
	results_pred_rows = []
	results_pred_metrics = []
	buffer = []
	processed = 0
	edge_queue = []  # list of (ts,u,v,w) for window management
	node_embeddings_history = []
	lstm = None
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	# Embedding cache and warm-start model
	EMB_CACHE_DIR = os.path.join(RESULTS_DIR, "emb_cache")
	os.makedirs(EMB_CACHE_DIR, exist_ok=True)
	w2v_model = None

	def expire(ts_now):
		limit = ts_now - window_seconds
		while edge_queue and edge_queue[0][0] < limit:
			_, u, v, w = edge_queue.pop(0)
			if G.has_edge(str(u), str(v)):
				G.remove_edge(str(u), str(v))

	# store predictions made at previous snapshot to evaluate now
	last_pred_partition = None
	last_pred_nodes = []
	last_pred_ts_target = None

	def snapshot(ts):
		nonlocal lstm
		nonlocal last_pred_partition, last_pred_nodes, last_pred_ts_target
		# Embeddings (cache -> warm-start -> fresh)
		cache_file = os.path.join(EMB_CACHE_DIR, f"emb_{processed}.csv")
		if os.path.exists(cache_file):
			emb = load_embeddings_csv(cache_file)
		else:
			nonlocal w2v_model
			if w2v_model is None:
				emb = generate_node2vec_embeddings(G, dimensions=emb_dim, num_walks=6, walk_length=30, p=1.0, q=1.0, window_size=10, epochs=1)
				# Cannot easily recover model from embeddings; keep None on first run
			else:
				w2v_model = warm_start_node2vec(G, w2v_model, num_walks=4, walk_length=20, p=1.0, q=1.0, epochs=1)
				emb = {str(n): (w2v_model.wv[str(n)].tolist() if str(n) in w2v_model.wv else [0.0]*emb_dim) for n in G.nodes()}
			save_embeddings_csv(emb, cache_file)
		node_embeddings_history.append(emb)
		# Clustering current step
		if len(emb) == 0:
			return {}, 0.0
		X = [emb[n] for n in sorted(emb.keys())]
		nodes_sorted = sorted(emb.keys())
		if clustering_method == "kmeans":
			kmeans = KMeans(n_clusters=num_clusters, n_init=5, random_state=42)
			labels = kmeans.fit_predict(X)
			partition = {n: int(c) for n, c in zip(nodes_sorted, labels)}
		else:
			# Build kNN graph in embedding space and run Louvain on it
			import numpy as np
			from community import community_louvain
			k = min(20, len(nodes_sorted)-1) if len(nodes_sorted) > 1 else 0
			H = nx.Graph()
			for n in nodes_sorted:
				H.add_node(n)
			Xmat = np.array(X)
			# cosine similarity
			norms = np.linalg.norm(Xmat, axis=1) + 1e-12
			Xn = Xmat / norms[:,None]
			# brute-force top-k per node (smallish snapshots)
			for i, n in enumerate(nodes_sorted):
				sims = Xn @ Xn[i]
				sims[i] = -1
				idx = np.argpartition(-sims, k)[:k]
				for j in idx:
					u, v = n, nodes_sorted[j]
					w = float(max(0.0, sims[j]))
					if not H.has_edge(u, v):
						H.add_edge(u, v, weight=w)
			comm = community_louvain.best_partition(H, weight="weight")
			partition = {n: int(c) for n, c in comm.items()}
		Q = calculate_modularity(G, partition)
		num_comms = len(set(partition.values())) if partition else 0
		# Evaluate last predictions against current partition (next-snapshot evaluation)
		if last_pred_partition is not None:
			from sklearn.metrics import adjusted_rand_score
			# compute NMI/ARI on common nodes
			common = set(last_pred_partition.keys()) & set(partition.keys())
			if common:
				nodes_eval = sorted(common)
				y_true = [partition[n] for n in nodes_eval]
				y_pred = [last_pred_partition[n] for n in nodes_eval]
				# label-invariant
				from .eval.metrics import calculate_nmi
				nmi_val = calculate_nmi({n:t for n,t in zip(nodes_eval,y_true)}, {n:p for n,p in zip(nodes_eval,y_pred)})
				ari_val = adjusted_rand_score(y_true, y_pred)
				# event (switch) prediction: did node change community from previous Ct to current Ct?
				# We approximated switch by comparing current Ct to predicted Ct+1; define switch_pred = (pred != Ct)
				switch_pred = [int(py != cy) for py, cy in zip(y_pred, [partition[n] for n in nodes_eval])]
				# Without ground-truth switches-at-t+1 separate from partition, use this as proxy accuracy (meaningful for dynamics)
				switch_acc = sum(1 - sp for sp in switch_pred) / len(switch_pred)
				results_pred_metrics.append({"ts": ts, "n_eval": len(nodes_eval), "nmi": nmi_val, "ari": ari_val, "switch_acc_proxy": switch_acc})
				last_pred_partition = None
		# Train or update LSTM if enough history
		if len(node_embeddings_history) >= seq_len:
			Xseq, nodes_seq = build_sequences(node_embeddings_history, seq_len)
			if Xseq.numel() > 0:
				with torch.no_grad():
					# Build targets from current clustering mapping
					target_map = {n: partition.get(n, -1) for n in nodes_seq}
					y = torch.tensor([target_map[n] for n in nodes_seq], dtype=torch.long)
				# Simple one-epoch fit
				if lstm is None:
					lstm = SeqLSTM(input_dim=emb_dim, hidden_dim=128, num_layers=1, num_classes=num_clusters).to(device)
				opt = torch.optim.Adam(lstm.parameters(), lr=1e-3)
				crit = torch.nn.CrossEntropyLoss()
				lstm.train()
				xb = Xseq.to(device)
				yb = y.to(device)
				opt.zero_grad()
				logits = lstm(xb)
				loss = crit(logits, yb)
				loss.backward()
				opt.step()
				# After training, generate next-snapshot predictions for nodes_seq
				lstm.eval()
				with torch.no_grad():
					logits = lstm(Xseq.to(device)).cpu()
					probs = torch.softmax(logits, dim=1)
					preds = torch.argmax(probs, dim=1).tolist()
					last_pred_partition = {n: int(c) for n, c in zip(nodes_seq, preds)}
					last_pred_nodes = nodes_seq
					last_pred_ts_target = ts
					for n, c, pmax in zip(nodes_seq, preds, probs.max(dim=1).values.tolist()):
						results_pred_rows.append({"ts_source": ts, "node": n, "pred_next_label": int(c), "pred_conf": float(pmax), "current_label": int(partition.get(n, -1))})
		return partition, Q

	def update(ts, u, v, w):
		expire(ts)
		u, v = str(u), str(v)
		G.add_edge(u, v, weight=w)
		edge_queue.append((ts, u, v, w))

	for i, row in df_stream.iterrows():
		buffer.append((row["ts"], row["src"], row["dst"], row["weight"]))
		if len(buffer) == 1000 or i == len(df_stream) - 1:
			for ts, u, v, w in buffer:
				update(ts, u, v, w)
				processed += 1
				if processed % snapshot_interval_edges == 0 or processed == len(df_stream):
					part, Q = snapshot(ts)
					results.append({"ts": ts, "edges_processed": processed, "modularity": Q, "num_communities": num_comms})
					print(f"Snapshot t={ts} | Edges={processed} | Q={Q:.4f}")
			buffer.clear()

	os.makedirs(RESULTS_DIR, exist_ok=True)
	outfile = os.path.join(RESULTS_DIR, "EmbLSTM_reddit_results.csv")
	pd.DataFrame(results).to_csv(outfile, index=False)
	print(f"Results saved: {outfile}")
	# Save prediction rows and metrics
	pd.DataFrame(results_pred_rows).to_csv(os.path.join(RESULTS_DIR, "EmbLSTM_predictions.csv"), index=False)
	pd.DataFrame(results_pred_metrics).to_csv(os.path.join(RESULTS_DIR, "EmbLSTM_pred_metrics.csv"), index=False)


if __name__ == "__main__":
	with open(CONFIG_PATH, "r") as f:
		cfg = yaml.safe_load(f)
	run_embedding_lstm(DEFAULT_STREAM_FILE, window_seconds=float(cfg.get("window_T_seconds", 7_776_000)), snapshot_interval_edges=int(cfg.get("snapshot_interval_edges", 10000)))


