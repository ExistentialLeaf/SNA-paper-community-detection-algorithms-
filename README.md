DLPTD: Dynamic Label Propagation with Temporal Decay
====================================================

This repository (projectnew) is a clean, from-scratch implementation of DLPTD with baselines, data processing, experiment runners, metrics, and plotting for the SNAP Reddit Hyperlinks dataset.

Project layout
--------------

- `configs/`: DLPTD configs
- `src/dlptd/model.py`: DLPTD streaming community detection
- `src/baselines/fast_lpa.py`: fast local label propagation baseline
- `src/baselines/louvain_snapshot.py`: Louvain on snapshot baseline
- `src/data_pipeline.py`: preprocess SNAP TSV to `(ts, src, dst, weight)` CSV
- `src/download_datasets.py`: download SNAP TSV
- `src/stream_simulator.py`: stream edges in batches to an update callback
- `src/run_experiment.py`: run DLPTD and log modularity snapshots
- `src/run_baselines.py`: run Louvain snapshot baseline
- `src/run_embeddings_lstm.py`: embedding+LSTM pipeline (node2vec + KMeans + LSTM)
- `src/eval/metrics.py`: modularity and NMI helpers
- `src/analysis/plot_results.py`: compare modularity over time across CSVs
- `data/raw/`: place raw TSVs (created on demand)
- `data/streams/`: processed stream CSV (created on demand)
- `results/`: experiment CSV outputs and plots

Setup
-----

1) Install dependencies

```bash
pip install -r projectnew/requirements.txt
```

2) Download dataset (or place TSV manually)

```bash
python -m projectnew.src.download_datasets
```

If download fails, manually put `soc-redditHyperlinks-body.tsv` in `projectnew/data/raw/`.

3) Preprocess to stream format

```bash
python -m projectnew.src.data_pipeline
```

This creates `projectnew/data/streams/reddit_hyperlinks_stream.csv`.

Run experiments
---------------

DLPTD (uses `configs/dlptd_default.yaml`):

```bash
python -m projectnew.src.run_experiment
```

Louvain snapshot baseline:

```bash
python -m projectnew.src.run_baselines
```

Plot results
------------

```bash
python -m projectnew.src.analysis.plot_results
```

Embedding + LSTM (alternative model)
------------------------------------

```bash
python -m projectnew.src.run_embeddings_lstm
```

This builds sliding-window graphs, computes node2vec embeddings, clusters with KMeans, and trains a small LSTM to predict next-step clusters.

Notes
-----

- Decay uses Unix seconds; tune `lambda` to match desired half-life.
- Modularity is computed on an undirected, weighted graph for simplicity.
- Increase `snapshot_interval_edges` for fewer, cheaper snapshots on large runs.


