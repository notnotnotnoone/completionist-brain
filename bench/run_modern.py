import sys, importlib, os
sys.path.insert(0, "/content")
if os.path.isdir("/content/out_modern"):
    for f in os.listdir("/content/out_modern"):
        os.remove(os.path.join("/content/out_modern", f))
import run_shootout
importlib.reload(run_shootout)
sys.argv = ["run_shootout.py", "--roster", "models_modern", "--skip-prefetch",
            "--out", "/content/out_modern", "--timing", "/content/out_modern/timings.json"]
run_shootout.main()
