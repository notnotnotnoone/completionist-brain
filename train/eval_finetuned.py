"""Evaluate merged finetuned finalists on the exact Stage 1b 600-target scoreboard."""
import json
import os
import sys

sys.path.insert(0, "/content")
import fastlab
import torch

FINALISTS = [
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M"),
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"),
    ("qwen3-0.6b-base", "Qwen/Qwen3-0.6B-Base"),
    ("granite-4.0-h-350m-base", "ibm-granite/granite-4.0-h-350m-base"),
    ("lfm2.5-230m", "LiquidAI/LFM2.5-230M-Base"),
]
OUT = "/content/out_ft"
TIMINGS = os.path.join(OUT, "timings.json")
os.makedirs(OUT, exist_ok=True)
targets = json.load(open("/content/targets.json", encoding="utf-8"))
timings = []
if os.path.exists(TIMINGS):
    timings = json.load(open(TIMINGS)).get("timings", [])
for slug, base in FINALISTS:
    label = "ft-" + slug
    only = [x.strip() for x in os.environ.get("EVAL_ONLY", "").split(",") if x.strip()]
    if only and label not in only and slug not in only:
        continue
    src = f"/content/finetuned/{slug}"
    if not os.path.exists(os.path.join(src, "config.json")):
        print("SKIP missing", slug, flush=True)
        continue
    link = f"/content/ft_eval/{label}"
    os.makedirs("/content/ft_eval", exist_ok=True)
    if os.path.lexists(link):
        os.unlink(link)
    os.symlink(src, link)
    print("EVAL", label, flush=True)
    st = fastlab.run_one(link, targets, OUT, TIMINGS)
    # rewrite model ids to the clean label and filename
    oldpath = os.path.join(OUT, link.replace("/", "__") + ".jsonl")
    newpath = os.path.join(OUT, label + ".jsonl")
    if os.path.exists(oldpath):
        with open(oldpath, encoding="utf-8") as f, open(newpath, "w", encoding="utf-8") as g:
            for line in f:
                rec = json.loads(line)
                rec["model"] = label
                g.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.remove(oldpath)
    if st.get("ok"):
        st["model"] = label
        st["base_model"] = base
    timings = [t for t in timings if t.get("model") not in (label, link)]
    timings.append(st)
    json.dump({"timings": timings}, open(TIMINGS, "w"), indent=1)
    print("EVAL_RESULT " + json.dumps({k: st.get(k) for k in ("model", "ok", "wall_s", "gpu_total_s", "python_overhead_s", "error")}), flush=True)
    torch.cuda.empty_cache()
print("EVAL_ALL_DONE", flush=True)
