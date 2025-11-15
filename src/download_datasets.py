import os
import requests


SNAP_BASE = "https://snap.stanford.edu/data/"
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)


def download_file(filename: str):
	url = f"{SNAP_BASE}{filename}"
	out = os.path.join(RAW_DIR, filename)
	if os.path.exists(out):
		print(f"Already exists: {out}")
		return out
	print(f"Downloading {url} ...")
	r = requests.get(url, stream=True, timeout=60)
	r.raise_for_status()
	with open(out, "wb") as f:
		for chunk in r.iter_content(chunk_size=8192):
			if chunk:
				f.write(chunk)
	print(f"Saved to {out}")
	return out


if __name__ == "__main__":
	download_file("soc-redditHyperlinks-body.tsv")


