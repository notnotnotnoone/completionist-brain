import importlib, os, sys
os.environ["TRAIN_TOKENS"] = "2000000"
os.environ["RETRAIN"] = "1"
os.environ["BATCH"] = "16"
os.environ["SEQ_LEN"] = "128"
os.environ["LR"] = "2e-4"
os.environ["LORA_R"] = "32"
sys.path.insert(0, "/content")
import train_finalists
train_finalists = importlib.reload(train_finalists)
r = train_finalists.train_one("lfm2.5-230m", "LiquidAI/LFM2.5-230M-Base")
print("LFM_DONE", r.get("status"), r.get("val_loss_before"), r.get("val_loss_after"), r.get("seconds"), r.get("error"), flush=True)
