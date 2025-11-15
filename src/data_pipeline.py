import os
from typing import Tuple
import pandas as pd


RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
STREAM_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "streams")
os.makedirs(STREAM_DIR, exist_ok=True)


def preprocess_reddit(raw_filename: str = "soc-redditHyperlinks-body.tsv") -> Tuple[str, pd.DataFrame]:
	path = os.path.join(RAW_DIR, raw_filename)
	if not os.path.exists(path):
		raise FileNotFoundError(f"Raw file not found: {path}")
	print(f"Preprocessing {raw_filename} ...")
	# TSV with headers (SNAP)
	df = pd.read_csv(path, sep="\t")
	df.rename(columns={
		"TIMESTAMP": "ts",
		"SOURCE_SUBREDDIT": "src",
		"TARGET_SUBREDDIT": "dst",
	}, inplace=True)
	# convert to unix seconds
	df["ts"] = pd.to_datetime(df["ts"]).astype("int64") // 10**9
	df["weight"] = 1.0
	stream = df[["ts", "src", "dst", "weight"]].copy().sort_values(by="ts")
	stream = stream[stream["src"] != stream["dst"]]
	stream.drop_duplicates(subset=["ts", "src", "dst"], inplace=True)
	outfile = os.path.join(STREAM_DIR, "reddit_hyperlinks_stream.csv")
	stream.to_csv(outfile, index=False)
	print(f"Saved stream: {outfile}")
	return outfile, stream


if __name__ == "__main__":
	preprocess_reddit()


