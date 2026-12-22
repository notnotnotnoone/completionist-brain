"""Build causal-conv1d + mamba-ssm from sdist for exactly sm_89 (L4) on torch 2.14/cu130.
Official prebuilt wheels only cover torch<=2.10 and fail to import on torch 2.14 with
undefined symbols; the sdist setup hardcodes 9 CUDA architectures, so patch to sm_89 only.
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

BUILD_DIR = "/content/kernel_build"
os.makedirs(BUILD_DIR, exist_ok=True)

import torch as _torch
_maj, _min = _torch.cuda.get_device_capability()
ARCH = f"compute_{_maj}{_min}"
SM = f"sm_{_maj}{_min}"
TLIST = f"{_maj}.{_min}"
print("target GPU arch", ARCH, SM, TLIST, flush=True)

ENV = dict(os.environ)
ENV["MAX_JOBS"] = "12"
ENV["TORCH_CUDA_ARCH_LIST"] = TLIST
ENV["FORCE_CUDA"] = "1"
ENV["CAUSAL_CONV1D_FORCE_BUILD"] = "TRUE"
ENV["MAMBA_FORCE_BUILD"] = "TRUE"


def fetch_sdist(pkg, ver):
    j = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/{ver}/json", timeout=30))
    url = [u["url"] for u in j["urls"] if u["packagetype"] == "sdist"][0]
    print("downloading", url, flush=True)
    data = urllib.request.urlopen(url, timeout=120).read()
    tf = tarfile.open(fileobj=__import__("io").BytesIO(data))
    dest = os.path.join(BUILD_DIR, f"{pkg}-{ver}")
    if os.path.exists(dest):
        shutil.rmtree(dest)
    tf.extractall(BUILD_DIR)
    # top-level extracted dir
    dirs = [os.path.join(BUILD_DIR, d) for d in os.listdir(BUILD_DIR) if os.path.isdir(os.path.join(BUILD_DIR, d)) and pkg.split("-")[0] in d.lower()]
    dirs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return dirs[0]


def patch_setup(root, pkg):
    sp = os.path.join(root, "setup.py")
    s = open(sp, encoding="utf-8").read()
    # replace all gencode arch pairs with a no-op `pass` so existing if blocks stay valid
    s2 = re.sub(r'cc_flag\.append\("-gencode"\)\s*\n\s*cc_flag\.append\("arch=compute_[^"]+"\)', "pass", s)
    # insert the single target-arch pair right after cc_flag = []
    s2 = s2.replace("cc_flag = []", f'cc_flag = ["-gencode", "arch={ARCH},code={SM}"]', 1)
    # do not let setup clear/override our arch list
    s2 = s2.replace('os.environ["TORCH_CUDA_ARCH_LIST"] = ""', f'os.environ["TORCH_CUDA_ARCH_LIST"] = "{TLIST}"')
    open(sp, "w", encoding="utf-8").write(s2)
    print("patched", sp, "remaining gencode pairs:", s2.count('cc_flag.append("-gencode")'), flush=True)


def build(pkg, ver, import_mod):
    t0 = time.time()
    root = fetch_sdist(pkg, ver)
    patch_setup(root, pkg)
    print("building", pkg, root, flush=True)
    p = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation",
                        "--force-reinstall", root], env=ENV)
    print(pkg, "build rc", p.returncode, "s", round(time.time() - t0, 1), flush=True)
    return p.returncode


# Uninstall broken prebuilt wheels first
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "causal-conv1d", "mamba-ssm"], env=ENV)
rc1 = build("causal-conv1d", "1.7.0", "causal_conv1d")
rc2 = build("mamba-ssm", "2.3.2.post1", "mamba_ssm")
for mod in ["causal_conv1d", "mamba_ssm"]:
    try:
        m = importlib.import_module(mod)
        print("IMPORT OK", mod, getattr(m, "__version__", ""), flush=True)
        if mod == "causal_conv1d":
            print("causal fn/update", hasattr(m, "causal_conv1d_fn"), hasattr(m, "causal_conv1d_update"), flush=True)
        else:
            for sub in ["mamba_ssm.ops.selective_scan_interface", "mamba_ssm.ops.triton.selective_state_update"]:
                try:
                    importlib.import_module(sub)
                    print("sub OK", sub, flush=True)
                except Exception as e:
                    print("sub FAIL", sub, type(e).__name__, str(e)[:200], flush=True)
    except Exception as e:
        print("IMPORT FAIL", mod, type(e).__name__, str(e)[:500], flush=True)
