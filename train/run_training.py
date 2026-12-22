import importlib
import os
import sys

os.environ["TRAIN_TOKENS"] = os.environ.get("RUN_TRAIN_TOKENS", "2000000")
os.environ["RETRAIN"] = "1"
os.environ["BATCH"] = os.environ.get("RUN_BATCH", "16")
os.environ["SEQ_LEN"] = "128"
os.environ["LR"] = os.environ.get("RUN_LR", "2e-4")
os.environ["LORA_R"] = "32"
os.environ.pop("ONLY", None)
sys.path.insert(0, "/content")
import train_finalists

train_finalists = importlib.reload(train_finalists)
print("RELOADED config:", train_finalists.TRAIN_TOKENS, train_finalists.BATCH, train_finalists.ONLY, flush=True)
train_finalists.main()
