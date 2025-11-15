import os
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = r"e:/Users/Desktop/research/snapaper/project_implementation_DLPTD"
MODEL_FILES = {
    "FastLPA": os.path.join(ROOT, "projectnew", "results", "FastLPA_reddit_results.csv"),
    "LouvainSnapshot": os.path.join(ROOT, "projectnew", "results", "LouvainSnapshot_reddit_results.csv"),
    "SlidingWindowLouvain": os.path.join(ROOT, "projectnew", "results", "SlidingWindowLouvain_reddit_results.csv"),
    "DLPTD": os.path.join(ROOT, "projectnew", "results", "DLPTD_reddit_results.csv"),
    "EmbLSTM": os.path.join(ROOT, "projectnew", "results", "EmbLSTM_reddit_results.csv"),
    "HybridLeidenWindowed": os.path.join(ROOT, "projectnew", "results", "HybridLeidenWindowed_reddit_results.csv"),
}

DEFAULT_RESULT_DIRS = [
    os.path.join(ROOT, "projectnew", "results"),
    os.path.join(ROOT, "hybrid_leiden_model", "results"),
]

OUT_DIR = os.path.join(ROOT, "analysis", "table3_figures")
os.makedirs(OUT_DIR, exist_ok=True)
sns.set(style="whitegrid")

COL_CANDS = {
    "modularity": ["modularity", "Q", "q", "mod"],
    "ari": ["ari", "temporal_stability_ari", "stability_ari", "avg_ari", "ARI"],
    "nmi": ["nmi", "NMI"],
}

def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def read_results_file(path):
    return pd.read_csv(path)

def locate_partition_files(method_name, results_path=None):
    """
    Search for per-snapshot partition/label files for method.
    Returns ordered list of file paths.
    """
    candidates = []
    search_dirs = set()
    if results_path:
        search_dirs.add(os.path.dirname(results_path))
    # common repo locations
    search_dirs.add(os.path.join(ROOT, "projectnew", "results"))
    search_dirs.add(os.path.join(ROOT, "projectnew", "partitions"))
    search_dirs.add(os.path.join(ROOT, "projectnew", "results", "partitions"))
    search_dirs.add(os.path.join(ROOT, "hybrid_leiden_model", "results"))
    search_dirs.add(os.path.join(ROOT, "hybrid_leiden_model", "partitions"))
    # patterns to look for
    patterns = [
        f"{method_name}*communities*.csv",
        f"{method_name}*labels*.csv",
        f"{method_name}*partitions*.csv",
        f"{method_name}*snapshot*.csv",
        f"{method_name}*_snapshot_*.csv",
        f"{method_name}_communities_*.csv",
        f"*_ {method_name} *_communities_*.csv".replace(" ", ""),  # no-op safe
    ]
    # also check folders named like method or method_partitions
    for d in list(search_dirs):
        if not os.path.isdir(d):
            continue
        # direct files matching patterns
        for p in patterns:
            candidates += glob.glob(os.path.join(d, p))
        # subfolders
        candidates += glob.glob(os.path.join(d, method_name + "*", "*.csv"))
        candidates += glob.glob(os.path.join(d, "*", method_name + "*", "*.csv"))
        candidates += glob.glob(os.path.join(d, method_name + "_partitions", "*.csv"))
    # dedupe & sort
    candidates = sorted(set(candidates))
    return candidates

def load_partition_df(path):
    """
    Load single partition CSV and normalize to DataFrame with columns ['node','label'].
    """
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    cols = [c.lower() for c in df.columns]
    # node column
    if "node" in cols:
        node_col = df.columns[cols.index("node")]
    elif "id" in cols:
        node_col = df.columns[cols.index("id")]
    elif "subreddit" in cols:
        node_col = df.columns[cols.index("subreddit")]
    else:
        node_col = df.columns[0]
    # label column
    if "label" in cols:
        label_col = df.columns[cols.index("label")]
    elif "community" in cols:
        label_col = df.columns[cols.index("community")]
    elif "comm" in cols:
        label_col = df.columns[cols.index("comm")]
    elif len(df.columns) > 1:
        label_col = df.columns[1]
    else:
        return None
    return df[[node_col, label_col]].rename(columns={node_col: "node", label_col: "label"}).dropna()

def try_load_label_snapshots(method_name, results_path=None):
    files = locate_partition_files(method_name, results_path=results_path)
    dfs = []
    for f in files:
        d = load_partition_df(f)
        if d is not None and not d.empty:
            dfs.append((f, d))
    # If filenames contain snapshot index or ts, try to sort by filename natural order
    dfs = sorted(dfs, key=lambda x: x[0])
    return [x[1] for x in dfs]

def compute_temporal_stability_scores(label_dfs):
    if not label_dfs or len(label_dfs) < 2:
        return np.nan, np.nan
    aris = []
    nmis = []
    for i in range(1, len(label_dfs)):
        a = label_dfs[i-1]
        b = label_dfs[i]
        nodes = set(a["node"]).intersection(set(b["node"]))
        if not nodes:
            continue
        a_map = a.set_index("node").loc[list(nodes)]["label"].values
        b_map = b.set_index("node").loc[list(nodes)]["label"].values
        try:
            aris.append(adjusted_rand_score(a_map, b_map))
            nmis.append(normalized_mutual_info_score(a_map, b_map))
        except Exception:
            continue
    if not aris:
        return np.nan, np.nan
    return float(np.mean(aris)), float(np.mean(nmis))

def summarize_df(df, name, result_path=None):
    mod_col = find_col(df, COL_CANDS["modularity"])
    ari_col = find_col(df, COL_CANDS["ari"])
    nmi_col = find_col(df, COL_CANDS["nmi"])

    summary = {}
    if mod_col:
        summary["avg_modularity"] = float(df[mod_col].mean())
        summary["max_modularity"] = float(df[mod_col].max())
    else:
        summary["avg_modularity"] = np.nan
        summary["max_modularity"] = np.nan

    # ARI: if present in CSV use it; otherwise try to compute from per-snapshot partitions
    if ari_col:
        summary["avg_ari"] = float(df[ari_col].mean())
    else:
        label_dfs = try_load_label_snapshots(name, results_path=result_path)
        a, _ = compute_temporal_stability_scores(label_dfs) if label_dfs else (np.nan, np.nan)
        summary["avg_ari"] = a

    # NMI: same approach
    if nmi_col:
        summary["avg_nmi"] = float(df[nmi_col].mean())
    else:
        label_dfs = try_load_label_snapshots(name, results_path=result_path)
        _, b = compute_temporal_stability_scores(label_dfs) if label_dfs else (np.nan, np.nan)
        summary["avg_nmi"] = b

    summary["n_snapshots"] = len(df)
    summary["source_file"] = name
    summary["raw"] = df
    return summary

def collect_specific_models(model_files):
    summaries = []
    for label, path in model_files.items():
        if not os.path.isfile(path):
            print(f"Warning: file not found {path} (skipping {label})")
            continue
        try:
            df = read_results_file(path)
        except Exception as e:
            print(f"Skipping {path}: read error {e}")
            continue
        s = summarize_df(df, label, result_path=path)
        s["file_path"] = path
        summaries.append(s)
    return summaries

def build_table3(summaries):
    table = []
    for s in summaries:
        table.append({
            "method": s["source_file"],
            "Q_bar": s["avg_modularity"],
            "Q_max": s["max_modularity"],
            "ARI_avg": s.get("avg_ari", np.nan),
            "NMI_avg": s.get("avg_nmi", np.nan),
            "n_snapshots": s["n_snapshots"],
            "file_path": s.get("file_path", "")
        })
    df = pd.DataFrame(table).sort_values("method").reset_index(drop=True)
    return df

def save_table(df):
    csv_path = os.path.join(OUT_DIR, "table3_summary.csv")
    tex_path = os.path.join(OUT_DIR, "table3_summary.tex")
    out_df = df[["method", "Q_bar", "Q_max", "ARI_avg", "NMI_avg"]]
    out_df.to_csv(csv_path, index=False)
    with open(tex_path, "w", encoding="utf8") as f:
        f.write("\\begin{tabular}{lrrrr}\n")
        f.write("\\hline\n")
        f.write("Method & $\\bar{Q}$ & $Q_{max}$ & ARI & NMI\\\\\n")
        f.write("\\hline\n")
        for _, r in out_df.iterrows():
            f.write(f"{r['method']} & {np.round(r['Q_bar'],3) if pd.notna(r['Q_bar']) else '-'} & "
                    f"{np.round(r['Q_max'],3) if pd.notna(r['Q_max']) else '-'} & "
                    f"{np.round(r['ARI_avg'],3) if pd.notna(r['ARI_avg']) else '-'} & "
                    f"{np.round(r['NMI_avg'],3) if pd.notna(r['NMI_avg']) else '-'} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")
    print(f"Saved CSV: {csv_path}\nSaved LaTeX: {tex_path}")

def plot_modularity_over_time(summaries):
    plt.figure(figsize=(10,6))
    colors = sns.color_palette("tab10")
    for i, s in enumerate(summaries):
        df = s["raw"]
        mod_col = find_col(df, COL_CANDS["modularity"])
        if mod_col is None: 
            continue
        y = df[mod_col].values
        x = np.arange(1, len(y)+1)
        label = s["source_file"]
        plt.plot(x, y, label=label, alpha=0.9, color=colors[i % len(colors)], linewidth=2)
    plt.xlabel("Snapshot index")
    plt.ylabel("Modularity (Q)")
    plt.title("Figure 3. Temporal Evolution of Modularity (Q)")
    plt.legend(fontsize="small", bbox_to_anchor=(1.02,1))
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "figure3_modularity_time.png")
    plt.savefig(p, dpi=200)
    plt.close()
    print("Saved:", p)

def plot_ari_nmi_comparison(summaries):
    rows = []
    for s in summaries:
        rows.append({
            "method": s["source_file"],
            "ARI": s.get("avg_ari", np.nan),
            "NMI": s.get("avg_nmi", np.nan)
        })
    comp_df = pd.DataFrame(rows).set_index("method")
    comp_df = comp_df.loc[sorted(comp_df.index)]
    if comp_df[["ARI","NMI"]].isna().all().all():
        print("Warning: no ARI/NMI values found for any method. Provide per-snapshot partition files for each method.")
    plt.figure(figsize=(10,5))
    comp_df.plot(kind="bar", rot=45, width=0.8)
    plt.title("Figure 4. Comparative Stability Scores (Avg ARI and NMI)")
    plt.ylabel("Score")
    plt.ylim(0,1)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "figure4_stability_scores.png")
    plt.savefig(p, dpi=200)
    plt.close()
    print("Saved:", p)

def plot_network_sample(stream_path, out_path, sample_edges=150, sample_nodes=60):
    if not os.path.isfile(stream_path):
        print(f"Stream file not found: {stream_path} (skipping network sample)")
        return
    try:
        df = pd.read_csv(stream_path)
    except Exception as e:
        print(f"Could not read stream file: {e}")
        return

    src_cands = ["source", "src", "from", "u", "subreddit_from", "subreddit"]
    tgt_cands = ["target", "dst", "to", "v", "subreddit_to"]
    sign_cands = ["sign", "edge_sign", "s", "label", "weight", "val"]

    src_col = find_col(df, src_cands) or df.columns[0]
    tgt_col = find_col(df, tgt_cands) or (df.columns[1] if len(df.columns) > 1 else None)
    sign_col = find_col(df, sign_cands)

    if "ts" in df.columns:
        median_ts = df["ts"].median()
        window = df[(df["ts"] >= median_ts - 7*24*3600) & (df["ts"] <= median_ts + 7*24*3600)]
        sample_df = window.sample(n=min(len(window), sample_edges), random_state=1) if len(window)>0 else df.sample(n=min(len(df), sample_edges), random_state=1)
    else:
        sample_df = df.sample(n=min(len(df), sample_edges), random_state=1)

    G = nx.DiGraph()
    for _, row in sample_df.iterrows():
        u = row[src_col]
        v = row[tgt_col] if tgt_col in row.index else None
        if pd.isna(u) or pd.isna(v):
            continue
        sign = None
        if sign_col and sign_col in row.index:
            sign = row[sign_col]
        try:
            s_val = None
            if sign is not None:
                s_val = int(sign)
            if s_val is None:
                G.add_edge(u, v)
            else:
                G.add_edge(u, v, sign=s_val)
        except Exception:
            G.add_edge(u, v)

    if G.number_of_nodes() > sample_nodes:
        deg = dict(G.degree())
        top_nodes = sorted(deg, key=deg.get, reverse=True)[:sample_nodes]
        G = G.subgraph(top_nodes).copy()

    plt.figure(figsize=(10,10))
    pos = nx.spring_layout(G, seed=2, k=0.3)
    edge_colors = []
    for u, v, d in G.edges(data=True):
        s = d.get("sign", None)
        if s is None:
            edge_colors.append("gray")
        else:
            try:
                s_int = int(s)
                edge_colors.append("green" if s_int > 0 else "red")
            except:
                edge_colors.append("gray")
    nx.draw_networkx_nodes(G, pos, node_size=80, node_color="tab:blue", alpha=0.9)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, arrowsize=8, alpha=0.7, width=1)
    nx.draw_networkx_labels(G, pos, font_size=8)
    plt.title("Figure 1. Visualization of a Sample from the Reddit Hyperlinks Network")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print("Saved network sample:", out_path)

def collect_results_from_dirs(result_dirs):
    files = []
    for d in result_dirs:
        if not os.path.isdir(d):
            continue
        files += glob.glob(os.path.join(d, "*.csv"))
    files = sorted(files)
    summaries = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            df = read_results_file(f)
        except Exception as e:
            print(f"Skipping {f}: read error {e}")
            continue
        s = summarize_df(df, name, result_path=f)
        s["file_path"] = f
        summaries.append(s)
    return summaries

def main(result_dirs):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--result-dirs", nargs="+", default=DEFAULT_RESULT_DIRS)
    args, _ = parser.parse_known_args()
    summaries = collect_specific_models(MODEL_FILES)
    if not summaries:
        summaries = collect_results_from_dirs(result_dirs)
        if not summaries:
            print("No CSV result files found. Exiting.")
            return

    table_df = build_table3(summaries)
    save_table(table_df)

    plot_modularity_over_time(summaries)
    plot_ari_nmi_comparison(summaries)

    stream_path = os.path.join(ROOT, "projectnew", "data", "streams", "reddit_hyperlinks_stream.csv")
    net_out = os.path.join(OUT_DIR, "figure1_network_sample.png")
    plot_network_sample(stream_path, net_out)

    print("All outputs saved in", OUT_DIR)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dirs", nargs="+", default=DEFAULT_RESULT_DIRS,
                        help="Result directories to scan (default: projectnew/results and hybrid_leiden_model/results)")
    args = parser.parse_args()
    main(args.result_dirs)