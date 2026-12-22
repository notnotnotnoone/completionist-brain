"""Stage 1 shootout: prefetch all weights in parallel, then benchmark and time each model."""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import traceback

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

sys.path.insert(0, "/content")
import importlib  # noqa: E402


def prefetch_one(repo):
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.perf_counter()
    try:
        info = HfApi().model_info(repo, files_metadata=False)
        files = [s.rfilename for s in info.siblings]
        pats = ["*.json", "*.txt", "*.model", "*.tiktoken", "*.py"]
        if any(f.endswith(".safetensors") for f in files):
            pats.append("*.safetensors")
        else:
            pats.append("*.bin")
        # include index json & tokenizers automatically via *.json
        snapshot_download(repo, allow_patterns=pats)
        return repo, True, time.perf_counter() - t0, ""
    except Exception as e:
        return repo, False, time.perf_counter() - t0, f"{type(e).__name__}: {str(e)[:200]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="/content/targets.json")
    ap.add_argument("--out", default="/content/out_fast")
    ap.add_argument("--timing", default="/content/out_fast/timings.json")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-prefetch", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--roster", default="models35")
    args = ap.parse_args()

    import models35  # noqa: F401
    import models_modern  # noqa: F401
    roster = importlib.import_module(args.roster)
    models = list(roster.MODELS)
    if args.only:
        want = set(args.only.split(","))
        models = [m for m in models if m in want]

    os.makedirs(args.out, exist_ok=True)
    t_script0 = time.perf_counter()

    prefetch_times = {}
    futures = {}
    pool = None
    if not args.skip_prefetch:
        pool = cf.ThreadPoolExecutor(max_workers=args.workers)
        for m in models:
            futures[m] = pool.submit(prefetch_one, m)
        print(f"prefetching {len(models)} repos with {args.workers} workers", flush=True)

    import torch
    import fastlab

    importlib.reload(fastlab)

    targets = json.load(open(args.targets, encoding="utf-8"))
    print(f"targets {len(targets)}", flush=True)

    timings = []
    failures = []
    total_wall = 0.0
    total_gpu = 0.0
    total_overhead = 0.0
    total_load = 0.0
    total_beam = 0.0
    t_bench0 = time.perf_counter()

    for i, m in enumerate(models):
        if m in futures:
            _, ok, dt, err = futures[m].result()
            prefetch_times[m] = round(dt, 2)
            if not ok:
                failures.append({"model": m, "stage": "prefetch", "error": err})
                print(f"[{i+1}/{len(models)}] PREFETCH-FAIL {m}: {err}", flush=True)
                continue
        st = fastlab.run_one(m, targets, args.out, args.timing)
        if st.get("ok"):
            timings.append(st)
            total_wall += st["wall_s"]
            total_gpu += st["gpu_total_s"]
            total_overhead += st["python_overhead_s"]
            total_beam += st.get("gpu_beam_s", 0.0)
            total_load += st["load_s"]
            print(
                f"[{i+1}/{len(models)}] {m} load={st['load_s']:.1f}s wall={st['wall_s']:.1f}s "
                f"gpu={st['gpu_total_s']:.2f}s(pf={st['gpu_prefill_s']:.2f},dec={st['gpu_decode_s']:.2f},beam={st.get('gpu_beam_s',0):.2f}) "
                f"py+other={st['python_overhead_s']:.2f}s peak={st['peak_vram_gb']:.1f}GB",
                flush=True,
            )
        else:
            failures.append({"model": m, "stage": "bench", "error": st.get("error", ""), "trace": st.get("trace", "")})
            print(f"[{i+1}/{len(models)}] FAIL {m}: {st.get('error','')}", flush=True)
        json.dump({"timings": timings, "failures": failures, "prefetch_times": prefetch_times},
                  open(args.timing, "w"), indent=1)
        if st.get("ok"):
            # reload module state cleanly not needed; gc in run_one
            pass

    if pool:
        pool.shutdown(wait=True)
    bench_elapsed = time.perf_counter() - t_bench0
    summary = {
        "n_ok": len(timings), "n_fail": len(failures),
        "bench_elapsed_s": bench_elapsed,
        "sum_wall_s": total_wall, "sum_gpu_s": total_gpu, "sum_gpu_beam_s": total_beam,
        "sum_python_overhead_s": total_overhead,
        "sum_load_s": total_load, "script_elapsed_s": time.perf_counter() - t_script0,
        "prefetch_times": prefetch_times,
    }
    json.dump({"summary": summary, "timings": timings, "failures": failures}, open(args.timing, "w"), indent=1)
    print("SUMMARY " + json.dumps(summary), flush=True)
    if failures:
        print("FAILURES " + json.dumps([{k: f[k] for k in ("model", "stage", "error")} for f in failures]), flush=True)


if __name__ == "__main__":
    main()
