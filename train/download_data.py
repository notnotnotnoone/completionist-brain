"""Download the public human-text datasets for Completionist training onto Colab disk."""
import json
import os
import time
from huggingface_hub import snapshot_download

ROOT = "/content/data_raw"
JOBS = [
    ("wildchat", "allenai/WildChat-4.8M", ["data/train-*.parquet"]),
    ("samsum", "knkarthick/samsum", ["train.csv", "validation.csv", "test.csv", "README.md"]),
    ("dailydialog", "roskoN/dailydialog", ["train.zip", "validation.zip", "test.zip", "dailydialog.py", "README.md"]),
    ("oasst2", "OpenAssistant/oasst2", ["data/*.parquet"]),
    ("aeslc", "Yale-LILY/aeslc", ["data/*.parquet"]),
    ("stackoverflow", "pacovaldez/stackoverflow-questions", ["data/**/*.parquet"]),
]

report = {}
for name, repo, patterns in JOBS:
    dest = os.path.join(ROOT, name)
    os.makedirs(dest, exist_ok=True)
    t0 = time.perf_counter()
    print(f"DOWNLOADING {name} <- {repo} patterns={patterns}", flush=True)
    for attempt in range(3):
        try:
            snapshot_download(repo_id=repo, repo_type="dataset", local_dir=dest,
                              allow_patterns=patterns, max_workers=8)
            break
        except Exception as e:
            print("  retry", attempt, type(e).__name__, str(e)[:200], flush=True)
            time.sleep(3)
    else:
        raise RuntimeError(f"download failed: {repo}")
    n_files = 0
    n_bytes = 0
    for dirpath, _, files in os.walk(dest):
        for fn in files:
            p = os.path.join(dirpath, fn)
            if os.path.isfile(p):
                n_files += 1
                n_bytes += os.path.getsize(p)
    dt = time.perf_counter() - t0
    report[name] = {"repo": repo, "files": n_files, "bytes": n_bytes, "gb": round(n_bytes / 1e9, 2), "seconds": round(dt, 1)}
    print(f"DONE {name}: {n_files} files, {n_bytes/1e9:.2f} GB in {dt:.1f}s", flush=True)
    json.dump(report, open("/content/data_raw/download_report.json", "w"), indent=1)
print("ALL_DOWNLOADS_DONE", json.dumps(report), flush=True)
