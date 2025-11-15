import os
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "..")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


def summarize_prediction_metrics():
	met_path = os.path.join(RESULTS_DIR, "EmbLSTM_pred_metrics.csv")
	if not os.path.exists(met_path):
		print("No prediction metrics found. Run run_embeddings_lstm first.")
		return
	df = pd.read_csv(met_path)
	print(df.tail())
	os.makedirs(PLOTS_DIR, exist_ok=True)
	plt.figure(figsize=(9,5))
	if "nmi" in df.columns:
		plt.plot(df["ts"], df["nmi"], label="NMI")
	if "ari" in df.columns:
		plt.plot(df["ts"], df["ari"], label="ARI")
	plt.xlabel("Timestamp (snapshot)")
	plt.ylabel("Score")
	plt.title("Next-snapshot prediction quality over time")
	plt.legend()
	plt.grid(True, linestyle=":", alpha=0.4)
	plt.tight_layout()
	out = os.path.join(PLOTS_DIR, "prediction_metrics_over_time.png")
	plt.savefig(out, dpi=200)
	print(f"Saved plot: {out}")


if __name__ == "__main__":
	summarize_prediction_metrics()


