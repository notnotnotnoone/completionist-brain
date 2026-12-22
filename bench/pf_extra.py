import concurrent.futures as cf
import sys, time
sys.path.insert(0, "/content")
from run_shootout import prefetch_one

extra = ["sshleifer/tiny-gpt2", "openai-community/gpt2-medium"]
t0 = time.perf_counter()
with cf.ThreadPoolExecutor(max_workers=4) as pool:
    for r in pool.map(prefetch_one, extra):
        print(r, flush=True)
print("total", round(time.perf_counter() - t0, 1))
