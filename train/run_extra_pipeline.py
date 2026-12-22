import os, runpy, sys, time
sys.path.insert(0, "/content")
t0 = time.perf_counter()
os.environ["WILDCHAT_FILES_LIMIT"] = "4"
os.environ["SO_FILES_LIMIT"] = "3"
print("=== download_extra", flush=True)
runpy.run_path("/content/download_extra.py", run_name="__main__")
print("=== prepare", round(time.perf_counter()-t0,1), flush=True)
runpy.run_path("/content/prepare_data.py", run_name="__main__")
print("=== tokens", round(time.perf_counter()-t0,1), flush=True)
runpy.run_path("/content/tokens_extra.py", run_name="__main__")
print("=== train lfm2.5-230m", round(time.perf_counter()-t0,1), flush=True)
runpy.run_path("/content/train_lfm.py", run_name="__main__")
print("=== EXTRA_PIPELINE_DONE", round(time.perf_counter()-t0,1), flush=True)
