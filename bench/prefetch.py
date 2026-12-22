import concurrent.futures as cf
import json, os, sys, time
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, "/content")
from models35 import MODELS
from run_shootout import prefetch_one

t0 = time.perf_counter()
res = []
with cf.ThreadPoolExecutor(max_workers=8) as pool:
    futs = [pool.submit(prefetch_one, m) for m in MODELS]
    for f in cf.as_completed(futs):
        repo, ok, dt, err = f.result()
        res.append({"repo": repo, "ok": ok, "s": round(dt, 1), "err": err})
        print(("OK " if ok else "FAIL ") + f"{repo} {dt:.1f}s {err}", flush=True)
total = time.perf_counter() - t0
print("PREFETCH_TOTAL", round(total, 1), "n_ok", sum(r["ok"] for r in res), "n", len(res), flush=True)
json.dump({"total_s": total, "results": res}, open("/content/prefetch.json", "w"), indent=1)
