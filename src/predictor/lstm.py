from typing import Dict, List, Tuple
import torch
import torch.nn as nn


class SeqLSTM(nn.Module):
	def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, num_classes: int, dropout: float = 0.1):
		super().__init__()
		self.rnn = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
		self.head = nn.Linear(hidden_dim, num_classes)

	def forward(self, x):
		# x: [B, T, D]
		out, _ = self.rnn(x)
		h = out[:, -1, :]
		logits = self.head(h)
		return logits


def build_sequences(node_embeddings_per_t: List[Dict[str, List[float]]], k: int) -> Tuple[torch.Tensor, List[str]]:
	"""Return tensor [N, T, D] and node order for nodes present at all T steps."""
	T = len(node_embeddings_per_t)
	assert T >= k
	common = set(node_embeddings_per_t[-k].keys())
	for i in range(T - k + 1, T):
		common &= set(node_embeddings_per_t[i].keys())
	nodes = sorted(list(common))
	if not nodes:
		return torch.empty(0), []
	D = len(next(iter(node_embeddings_per_t[-1].values())))
	X = torch.zeros(len(nodes), k, D)
	for i, n in enumerate(nodes):
		for t in range(k):
			X[i, t, :] = torch.tensor(node_embeddings_per_t[T - k + t][n])
	return X, nodes


