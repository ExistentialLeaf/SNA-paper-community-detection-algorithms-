import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "..")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


def load_last_embeddings():
    cache_dir = os.path.join(RESULTS_DIR, "emb_cache")
    if not os.path.isdir(cache_dir):
        raise FileNotFoundError("Embedding cache not found. Run the embeddings pipeline first.")
    files = [f for f in os.listdir(cache_dir) if f.startswith("emb_") and f.endswith(".csv")]
    if not files:
        raise FileNotFoundError("No cached embeddings found.")
    files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
    last = files[-1]
    path = os.path.join(cache_dir, last)
    df = pd.read_csv(path, header=None)
    nodes = df.iloc[:, 0].astype(str).tolist()
    X = df.iloc[:, 1:].astype(float).values
    return nodes, X


def build_knn_graph(nodes, X, k=20):
    n = len(nodes)
    if n <= 1:
        return nx.Graph()
    # cosine similarity matrix
    norms = np.linalg.norm(X, axis=1) + 1e-12
    Xn = X / norms[:, None]
    G = nx.Graph()
    for u in nodes:
        G.add_node(u)
    for i, u in enumerate(nodes):
        sims = Xn @ Xn[i]
        sims[i] = -1
        kk = min(k, n - 1)
        idx = np.argpartition(-sims, kk)[:kk]
        for j in idx:
            v = nodes[j]
            w = float(max(0.0, sims[j]))
            if not G.has_edge(u, v):
                G.add_edge(u, v, weight=w)
    return G


def draw_knn_graph(G, title="Embedding kNN Graph", outfile_png=None):
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, k=0.15, iterations=50, weight="weight", seed=42)
    weights = [G[u][v].get("weight", 1.0) for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_size=10, alpha=0.7)
    nx.draw_networkx_edges(G, pos, width=[0.5 + 2.0 * w for w in weights], alpha=0.2)
    plt.title(title)
    plt.axis("off")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    if outfile_png is None:
        outfile_png = os.path.join(PLOTS_DIR, "embedding_knn_graph.png")
    plt.tight_layout()
    plt.savefig(outfile_png, dpi=200)
    print(f"Saved graph image: {outfile_png}")


def export_graph(G):
    # Export GraphML for Gephi
    graphml_path = os.path.join(RESULTS_DIR, "embedding_knn.graphml")
    nx.write_graphml(G, graphml_path)
    print(f"Saved GraphML: {graphml_path}")
    # Optionally export DOT if pygraphviz is available
    try:
        from networkx.drawing.nx_agraph import write_dot
        dot_path = os.path.join(RESULTS_DIR, "embedding_knn.dot")
        write_dot(G, dot_path)
        print(f"Saved DOT: {dot_path}")
    except Exception:
        pass


if __name__ == "__main__":
    nodes, X = load_last_embeddings()
    G = build_knn_graph(nodes, X, k=20)
    draw_knn_graph(G)
    export_graph(G)


