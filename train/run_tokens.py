import os
import subprocess
import sys

os.environ.setdefault("TRAIN_TOKEN_BUDGET", "2500000")
os.environ.setdefault("VAL_TOKENS_PER_BUCKET", "60000")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=False)
import transformers
print("transformers", transformers.__version__, flush=True)
sys.path.insert(0, "/content")
import build_tokens
build_tokens.main()
