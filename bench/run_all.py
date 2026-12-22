import sys, time, traceback
sys.path.insert(0, "/content")
import lab
for name in sys.argv[1:]:
    t = time.time()
    try:
        lab.run_model(name, per_set=150)
        print(f"DONE {name} {time.time()-t:.0f}s", flush=True)
    except Exception as e:
        print(f"FAIL {name} {repr(e)[:300]}", flush=True)
