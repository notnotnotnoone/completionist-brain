import os, subprocess, sys, time
env = dict(os.environ)
env["MAX_JOBS"] = "8"
env["TORCH_CUDA_ARCH_LIST"] = "8.9"
env["FORCE_CUDA"] = "1"

def run(cmd):
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=env)
    print("rc", p.returncode, flush=True)
    return p.returncode

run([sys.executable, "-m", "pip", "uninstall", "-y", "causal-conv1d", "mamba-ssm"])
t0 = time.time()
rc1 = run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "--force-reinstall", "causal-conv1d==1.7.0"])
print("causal build s", round(time.time()-t0, 1), "rc", rc1, flush=True)
t1 = time.time()
rc2 = run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "--force-reinstall", "mamba-ssm==2.3.2.post1"])
print("mamba build s", round(time.time()-t1, 1), "rc", rc2, flush=True)
import importlib
for mod in ["causal_conv1d", "mamba_ssm"]:
    try:
        m = importlib.import_module(mod)
        print("IMPORT OK", mod, getattr(m, "__version__", ""), flush=True)
        if mod == "causal_conv1d":
            print("causal fn", hasattr(m, "causal_conv1d_fn"), hasattr(m, "causal_conv1d_update"), flush=True)
        else:
            try:
                import mamba_ssm.ops.selective_scan_interface  # noqa
                print("mamba selective_scan import OK", flush=True)
            except Exception as e:
                print("mamba op import fail", type(e).__name__, str(e)[:300], flush=True)
    except Exception as e:
        print("IMPORT FAIL", mod, type(e).__name__, str(e)[:500], flush=True)
