import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = r"e:\Users\Desktop\research\snapaper\project_implementation_DLPTD"
RESULTS_DIR = os.path.join(ROOT, "projectnew", "results")
OUT_DIR = os.path.join(ROOT, "analysis", "table3_figures")
TABLE_PATH = os.path.join(OUT_DIR, "table3_summary.csv")
os.makedirs(OUT_DIR, exist_ok=True)

EMB_FILE = os.path.join(RESULTS_DIR, "EmbLSTM_pred_metrics.csv")
HYB_FILE = os.path.join(RESULTS_DIR, "HybridLeidenWindowed_reddit_results_extra stuff.csv")

def mean_col_if_exists(df, colnames):
    for c in colnames:
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce")
            if vals.dropna().size:
                return float(vals.mean())
    return float("nan")

def read_emb_metrics(path):
    if not os.path.isfile(path):
        return math.nan
    df = pd.read_csv(path)
    ari = mean_col_if_exists(df, ["ari","ARI","adjusted_rand_index","adjusted_rand"])
    return ari

def read_hybrid_metrics(path):
    if not os.path.isfile(path):
        return math.nan
    df = pd.read_csv(path)
    ari = mean_col_if_exists(df, ["temporal_stability_ari","ari","ARI"])
    return ari

# load ARI values
emb_ari = read_emb_metrics(EMB_FILE)
hyb_ari = read_hybrid_metrics(HYB_FILE)

# Build dataframe (only ARI)
rows = []
if not math.isnan(emb_ari):
    rows.append({"method":"EmbLSTM", "ARI": emb_ari})
if not math.isnan(hyb_ari):
    rows.append({"method":"HybridLeidenWindowed", "ARI": hyb_ari})

fig_df = pd.DataFrame(rows).set_index("method") if rows else pd.DataFrame(columns=["ARI"])

# Plot ARI only, y-axis capped at 0.4
if fig_df.empty or fig_df["ARI"].isna().all():
    print("No ARI values found for the two models; nothing to plot.")
else:
    plt.figure(figsize=(5,4))
    ax = fig_df.plot(kind="bar", legend=False, color=["#1f77b4","#2ca02c"][:len(fig_df)])
    ax.set_ylabel("ARI")
    ax.set_ylim(0, 0.4)
    ax.set_xticklabels(fig_df.index, rotation=0)
    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "figure4_two_models_ARI_only.png")
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("Saved ARI-only figure to:", out_png)

# Update table3_summary.csv ARI_avg column for the two models
if os.path.isfile(TABLE_PATH):
    table = pd.read_csv(TABLE_PATH)
else:
    # create minimal table if missing
    table = pd.DataFrame({
        "method": ["FastLPA","LouvainSnapshot","SlidingWindowLouvain","DLPTD","EmbLSTM","HybridLeidenWindowed"],
        "Q_bar": [np.nan]*6,
        "Q_max": [np.nan]*6,
        "ARI_avg": [np.nan]*6,
        "NMI_avg": [np.nan]*6
    })

if "ARI_avg" not in table.columns:
    table["ARI_avg"] = np.nan

table.loc[table['method']=="EmbLSTM", 'ARI_avg'] = emb_ari
table.loc[table['method']=="HybridLeidenWindowed", 'ARI_avg'] = hyb_ari

table.to_csv(TABLE_PATH, index=False)
print("Updated table saved to:", TABLE_PATH)