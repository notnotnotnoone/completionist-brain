"""Summarise all fastlab jsonl files in a folder with analyze.py metrics + timing."""
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, "/content")
try:
    _H = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _H)
except NameError:
    pass
import analyze


def main(folder="/content/out_fast", timing_path=None):
    models = analyze.load(folder)
    timing = {}
    if timing_path and os.path.exists(timing_path):
        for t in json.load(open(timing_path)).get("timings", []):
            timing[t["model"]] = t
    rows = []
    for name in sorted(models, key=lambda m: (models[m]["params"], m)):
        seqs = models[name]["seqs"]
        acc = analyze.accuracy(seqs)
        tau, g = analyze.gate_for_precision(seqs)
        ung = analyze.simulate(seqs, 5, 0.0)
        t = timing.get(name, {})
        row = {
            "model": name,
            "params_m": round(models[name]["params"] / 1e6, 1),
            "top1_k0": round(acc[0][0], 4),
            "top1_k1": round(acc[1][0], 4),
            "top1_k2": round(acc[2][0], 4),
            "top1_k3": round(acc[3][0], 4),
            "top3_k2": round(acc[2][1], 4),
            "ungated_saved": round(ung["saved"], 1),
            "ungated_wrong": round(ung["wrong"], 1),
            "gate_tau": tau,
            "gated_saved": round(g["saved"], 1),
            "gated_wrong": round(g["wrong"], 1),
            "gated_precision": round(g["precision"], 3),
            "wall_s": round(t.get("wall_s", 0), 2),
            "gpu_s": round(t.get("gpu_total_s", 0), 2),
            "gpu_prefill_s": round(t.get("gpu_prefill_s", 0), 2),
            "gpu_decode_s": round(t.get("gpu_decode_s", 0), 2),
            "gpu_beam_s": round(t.get("gpu_beam_s", 0), 2),
            "py_overhead_s": round(t.get("python_overhead_s", 0), 2),
            "load_s": round(t.get("load_s", t.get("load_s", 0)), 2),
            "peak_vram_gb": round(t.get("peak_vram_gb", 0), 1),
        }
        rows.append(row)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/content/out_fast",
         sys.argv[2] if len(sys.argv) > 2 else "/content/out_fast/timings.json")
