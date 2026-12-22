import importlib
import os
import sys

sys.path.insert(0, "/content")
if os.environ.get("RUN_FASTLAB_DTYPE"):
    os.environ["FASTLAB_DTYPE"] = os.environ["RUN_FASTLAB_DTYPE"]
import fastlab
fastlab = importlib.reload(fastlab)
import eval_finetuned  # executes its top-level loop; imports the reloaded fastlab
