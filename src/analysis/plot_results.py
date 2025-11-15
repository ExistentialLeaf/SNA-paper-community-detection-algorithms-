import os
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "..")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


def plot_modularity_over_time(label_to_csv):
	os.makedirs(PLOTS_DIR, exist_ok=True)
	plt.figure(figsize=(9, 5))
	for label, fname in label_to_csv.items():
		path = os.path.join(RESULTS_DIR, fname)
		if not os.path.exists(path):
			print(f"Skip {label}: missing {path}")
			continue
		df = pd.read_csv(path).sort_values(by="edges_processed")
		plt.plot(df["edges_processed"], df["modularity"], label=label)
	plt.xlabel("Edges processed")
	plt.ylabel("Modularity (Q)")
	plt.title("Modularity vs. Edges Processed")
	plt.grid(True, linestyle=":", alpha=0.4)
	plt.legend()
	plt.tight_layout()
	out = os.path.join(PLOTS_DIR, "modularity_over_time.png")
	plt.savefig(out, dpi=200)
	print(f"Saved plot: {out}")


def plot_num_communities_over_time(label_to_csv):
	os.makedirs(PLOTS_DIR, exist_ok=True)
	plt.figure(figsize=(9, 5))
	for label, fname in label_to_csv.items():
		path = os.path.join(RESULTS_DIR, fname)
		if not os.path.exists(path):
			continue
		df = pd.read_csv(path)
		if "num_communities" in df.columns:
			df = df.sort_values(by="edges_processed")
			plt.plot(df["edges_processed"], df["num_communities"], label=label)
	plt.xlabel("Edges processed")
	plt.ylabel("# Communities")
	plt.title("Number of Communities vs. Edges Processed")
	plt.grid(True, linestyle=":", alpha=0.4)
	plt.legend()
	plt.tight_layout()
	out = os.path.join(PLOTS_DIR, "num_communities_over_time.png")
	plt.savefig(out, dpi=200)
	print(f"Saved plot: {out}")


if __name__ == "__main__":
	labels_to_files = {
		"DLPTD": "DLPTD_reddit_results.csv",
		"LouvainSnapshot": "LouvainSnapshot_reddit_results.csv",
		"SlidingWindowLouvain": "SlidingWindowLouvain_reddit_results.csv",
		"FastLPA": "FastLPA_reddit_results.csv",
		"EmbLSTM": "EmbLSTM_reddit_results.csv",
		"WindowedHybridLeiden": "HybridLeidenWindowed_reddit_results.csv",
	}
	plot_modularity_over_time(labels_to_files)
	plot_num_communities_over_time(labels_to_files)


