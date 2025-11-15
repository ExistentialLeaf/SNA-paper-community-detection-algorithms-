import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "..")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


def plot_last_cached_embeddings():
	cache_dir = os.path.join(RESULTS_DIR, "emb_cache")
	if not os.path.isdir(cache_dir):
		print("Embedding cache directory not found.")
		return
	files = [f for f in os.listdir(cache_dir) if f.startswith("emb_") and f.endswith(".csv")]
	if not files:
		print("No cached embeddings found.")
		return
	files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
	last = files[-1]
	path = os.path.join(cache_dir, last)
	df = pd.read_csv(path, header=None)
	nodes = df.iloc[:,0].astype(str).tolist()
	X = df.iloc[:,1:].astype(float).values
	# PCA to 2D for quick viz
	pca = PCA(n_components=2, random_state=42)
	X2 = pca.fit_transform(X)
	os.makedirs(PLOTS_DIR, exist_ok=True)
	plt.figure(figsize=(8,6))
	plt.scatter(X2[:,0], X2[:,1], s=4, alpha=0.6)
	plt.title("Embedding scatter (PCA 2D) - last snapshot")
	plt.xlabel("PC1")
	plt.ylabel("PC2")
	plt.tight_layout()
	out = os.path.join(PLOTS_DIR, "embedding_scatter_last.png")
	plt.savefig(out, dpi=200)
	print(f"Saved plot: {out}")


if __name__ == "__main__":
	plot_last_cached_embeddings()


