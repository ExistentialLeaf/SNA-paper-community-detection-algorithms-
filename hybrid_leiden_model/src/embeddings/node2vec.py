import random
from typing import Dict, Any, List
import networkx as nx
from gensim.models import Word2Vec
import os
import pandas as pd


def _node2vec_walk(G: nx.Graph, start: str, walk_length: int, p: float, q: float) -> List[str]:
	walk = [start]
	if G.degree(start) == 0:
		return walk
	prev = None
	curr = start
	for _ in range(1, walk_length):
		neighbors = list(G.neighbors(curr))
		if not neighbors:
			break
		if prev is None:
			next_node = random.choice(neighbors)
		else:
			probs = []
			for nb in neighbors:
				if nb == prev:
					probs.append(1.0 / p)
				elif G.has_edge(nb, prev):
					probs.append(1.0)
				else:
					probs.append(1.0 / q)
			# normalize
			sum_p = sum(probs)
			if sum_p <= 0:
				next_node = random.choice(neighbors)
			else:
				r = random.random() * sum_p
				acc = 0.0
				next_node = neighbors[-1]
				for nb, pr in zip(neighbors, probs):
					acc += pr
					if acc >= r:
						next_node = nb
						break
		prev, curr = curr, next_node
		walk.append(curr)
	return walk


def _generate_walks(G: nx.Graph, num_walks: int, walk_length: int, p: float, q: float, seed: int = 42) -> List[List[str]]:
    random.seed(seed)
    nodes = [str(n) for n in G.nodes()]
    walks: List[List[str]] = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for n in nodes:
            walks.append(_node2vec_walk(G, n, walk_length, p, q))
    return walks


def generate_node2vec_embeddings(G: nx.Graph, dimensions: int = 64, num_walks: int = 10, walk_length: int = 40, p: float = 1.0, q: float = 1.0, window_size: int = 10, min_count: int = 1, workers: int = 2, epochs: int = 1, seed: int = 42) -> Dict[str, List[float]]:
	random.seed(seed)
	nodes = [str(n) for n in G.nodes()]
	walks = _generate_walks(G, num_walks, walk_length, p, q, seed)
	model = Word2Vec(
		sentences=walks,
		vector_size=dimensions,
		window=window_size,
		min_count=min_count,
		workers=workers,
		epochs=epochs,
		sg=1,
		seed=seed,
	)
	embeddings: Dict[str, List[float]] = {}
	for n in nodes:
		if n in model.wv:
			embeddings[n] = model.wv[n].tolist()
		else:
			embeddings[n] = [0.0] * dimensions
	return embeddings


def save_embeddings_csv(embeddings: Dict[str, List[float]], outfile: str):
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    rows = [(n, *vec) for n, vec in embeddings.items()]
    df = pd.DataFrame(rows)
    df.to_csv(outfile, index=False, header=False)


def load_embeddings_csv(infile: str) -> Dict[str, List[float]]:
    df = pd.read_csv(infile, header=None)
    emb: Dict[str, List[float]] = {}
    for _, row in df.iterrows():
        node = str(row.iloc[0])
        vec = row.iloc[1:].astype(float).tolist()
        emb[node] = vec
    return emb


def warm_start_node2vec(G: nx.Graph, prev_model: Word2Vec, num_walks: int = 6, walk_length: int = 30, p: float = 1.0, q: float = 1.0, epochs: int = 1, seed: int = 42) -> Word2Vec:
    walks = _generate_walks(G, num_walks, walk_length, p, q, seed)
    prev_model.build_vocab(walks, update=True)
    prev_model.train(walks, total_examples=len(walks), epochs=epochs)
    return prev_model


