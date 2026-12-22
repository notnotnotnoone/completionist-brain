"""Prepare the Colab L4 runtime for Stage 1b (run once, then verify)."""
import importlib
import json
import os
import re
import subprocess
import sys
import urllib.request

def run(cmd, check=False, capture=False):
    print("+", " ".join(cmd), flush=True)
    if capture:
        p = subprocess.run(cmd, capture_output=True, text=True)
        out = (p.stdout or "") + (p.stderr or "")
        print(out[-4000:], flush=True)
        return p
    p = subprocess.run(cmd)
    if check and p.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")
    return p

print("HF_TOKEN present:", bool(os.environ.get("HF_TOKEN")), flush=True)
print("python:", sys.version, flush=True)
try:
    import torch
    print("torch:", torch.__version__, "cuda:", torch.version.cuda, "device:",
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, flush=True)
except Exception as e:
    print("torch probe error", e, flush=True)

# 1) latest transformers (user asked to upgrade)
run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=False)
import transformers
importlib.reload(transformers)
print("transformers:", transformers.__version__, flush=True)

# 2) install prebuilt mamba-ssm + causal-conv1d wheels matching runtime if available;
#    official release wheels currently cover up to torch 2.10/cu13 cp313, so try exact match first,
#    then closest cu13 wheel, and report import status honestly.
torch_v = torch.__version__.split("+")[0]
cu_tag = "cu13" if str(torch.version.cuda).startswith("13") else ("cu12" if str(torch.version.cuda).startswith("12") else "cu11")
try:
    import packaging.version as pv
    tmajor = ".".join(torch_v.split(".")[:2])
except Exception:
    tmajor = torch_v

def gh_release(repo):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/latest", headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

def choose_wheel(repo, pkg):
    rel = gh_release(repo)
    assets = rel.get("assets", [])
    candidates = []
    for a in assets:
        n = a["name"]
        if not (n.endswith(".whl") and "cp313" in n and "linux_x86_64" in n):
            continue
        if cu_tag not in n:
            continue
        # prefer matching torch minor, then highest listed torch
        m = re.search(r"torch(\d+\.\d+)", n)
        tv = m.group(1) if m else ""
        rank = 0 if tv == tmajor else 1
        candidates.append((rank, tv, n, a["browser_download_url"]))
    if not candidates:
        return None, [a["name"] for a in assets if "cp313" in a["name"] and "linux_x86_64" in a["name"]][:20]
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0], None

for repo, pkg in [("Dao-AILab/causal-conv1d", "causal-conv1d"), ("state-spaces/mamba", "mamba-ssm")]:
    pick, avail = choose_wheel(repo, pkg)
    if pick is None:
        print(f"NO PREBUILT WHEEL for {pkg}: available cp313 assets sample = {avail}", flush=True)
        continue
    rank, tv, name, url = pick
    print(f"installing prebuilt {pkg}: {name} (exact_match={rank==0}, runtime_torch={tmajor})", flush=True)
    p = run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", url], capture=True)
    print(f"pip rc={p.returncode}", flush=True)

for mod in ["causal_conv1d", "mamba_ssm"]:
    try:
        m = importlib.import_module(mod)
        print("IMPORT OK", mod, getattr(m, "__version__", "") or getattr(m, "__file__", ""), flush=True)
    except Exception as e:
        print("IMPORT FAIL", mod, f"{type(e).__name__}: {str(e)[:300]}", flush=True)

# print wheel versions if any
p = run([sys.executable, "-m", "pip", "list"], capture=True)
for line in p.stdout.splitlines():
    if any(k in line.lower() for k in ["transformers", "mamba", "causal", "torch", "accelerate", "tokenizers"]):
        print("PKG", line, flush=True)
