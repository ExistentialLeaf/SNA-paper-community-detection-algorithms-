import os
import time
from typing import Callable, Any, List
import pandas as pd


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
STREAM_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "streams")
DEFAULT_STREAM_FILE = os.path.join(STREAM_DIR, "reddit_hyperlinks_stream.csv")

UpdateCallback = Callable[[float, Any, Any, float], None]


def simulate_stream(stream_csv_path: str, update_callback: UpdateCallback, batch_size: int = 1000):
	df = pd.read_csv(stream_csv_path)
	df = df.sort_values(by="ts")
	start = time.time()
	processed = 0
	buf: List[tuple] = []
	for i, row in df.iterrows():
		buf.append((row["ts"], row["src"], row["dst"], row["weight"]))
		if len(buf) == batch_size or i == len(df) - 1:
			for ts, u, v, w in buf:
				update_callback(ts, u, v, w)
			processed += len(buf)
			buf.clear()
			if processed and processed % 10000 == 0:
				elapsed = time.time() - start
				print(f"Processed {processed} edges | {processed/elapsed:.0f} edges/sec")
	print(f"Simulation finished. Total edges processed: {processed}")


