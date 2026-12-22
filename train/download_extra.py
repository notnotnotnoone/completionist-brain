import concurrent.futures as cf
import json, os, time
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from huggingface_hub import snapshot_download

ROOT = "/content/data_raw"
JOBS = [
    ("wildchat", "allenai/WildChat-4.8M", [f"data/train-{i:05d}-of-00086.parquet" for i in range(4)]),
    ("samsum", "knkarthick/samsum", ["train.csv", "validation.csv", "test.csv"]),
    ("dailydialog", "roskoN/dailydialog", ["train.zip", "validation.zip", "test.zip"]),
    ("oasst2", "OpenAssistant/oasst2", ["data/*.parquet"]),
    ("aeslc", "Yale-LILY/aeslc", ["data/*.parquet"]),
    ("stackoverflow", "pacovaldez/stackoverflow-questions", [f"data/post_questions_train/post_questions_train_{i:012d}.parquet" for i in range(3)]),
]

def dl(job):
    name, repo, patterns = job
    dest = os.path.join(ROOT, name)
    os.makedirs(dest, exist_ok=True)
    t0 = time.perf_counter()
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=dest, allow_patterns=patterns, max_workers=6)
    return name, round(time.perf_counter()-t0,1)

t0=time.perf_counter()
with cf.ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(dl, JOBS): print("DL", r, flush=True)
print("extra download total", round(time.perf_counter()-t0,1), flush=True)
