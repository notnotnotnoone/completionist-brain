import importlib
import subprocess
import sys

try:
    import wordfreq  # noqa: F401
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "wordfreq"])

sys.path.insert(0, "/content")
import stage0_ngram

importlib.reload(stage0_ngram)
stage0_ngram.main()
