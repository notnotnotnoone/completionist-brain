import os, sys
os.environ["TRAIN_TOKEN_BUDGET"] = "2500000"
os.environ["VAL_TOKENS_PER_BUCKET"] = "60000"
sys.path.insert(0, "/content")
import build_tokens
build_tokens.FINALISTS = [("lfm2.5-230m", "LiquidAI/LFM2.5-230M-Base")]
build_tokens.main()
