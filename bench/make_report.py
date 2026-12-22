"""Build markdown report from fastlab outputs + timings."""
import json, os, sys
sys.path.insert(0, "/content")
sys.path.insert(0, os.path.dirname(__file__))
import analyze


def load_timing(path):
    if not os.path.exists(path):
        return {}
    j = json.load(open(path))
    return {t["model"]: t for t in j.get("timings", [])}


def main(folder="/content/out_fast", timing_path="/content/out_fast/timings.json", out_md=None):
    models = analyze.load(folder)
    timings = load_timing(timing_path)
    rows = []
    for name, m in models.items():
        seqs = m["seqs"]
        acc = analyze.accuracy(seqs)
        tau, g = analyze.gate_for_precision(seqs)
        ung = analyze.simulate(seqs, 5, 0.0)
        t = timings.get(name, {})
        rows.append({
            "model": name, "params_m": round(m["params"] / 1e6, 1),
            "top1_k0": acc[0][0], "top1_k1": acc[1][0], "top1_k2": acc[2][0], "top1_k3": acc[3][0],
            "top3_k2": acc[2][1],
            "ungated_saved": ung["saved"], "ungated_wrong": ung["wrong"],
            "tau": tau, "gated_saved": g["saved"], "gated_wrong": g["wrong"],
            "gated_precision": g["precision"],
            "wall_s": t.get("wall_s"), "load_s": t.get("load_s"), "gpu_s": t.get("gpu_total_s"),
            "gpu_pf": t.get("gpu_prefill_s"), "gpu_dec": t.get("gpu_decode_s"), "gpu_beam": t.get("gpu_beam_s"),
            "py_s": t.get("python_overhead_s"), "peak_gb": t.get("peak_vram_gb"),
        })
    rows.sort(key=lambda r: (-r["gated_saved"], r["params_m"]))
    lines = []
    lines.append("| model | params | top1 k2 | top3 k2 | ungated saved/wrong | tau | gated saved/wrong | precision | wall s | load s | GPU ps/dec/beam | Python s |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        tau = "-" if r["tau"] is None else f"{r['tau']:.2f}"
        gpu = "-"
        if r["gpu_s"] is not None:
            gpu = f"{r['gpu_pf']:.1f}/{r['gpu_dec']:.1f}/{r['gpu_beam']:.1f}"
        lines.append(
            f"| {r['model']} | {r['params_m']:.0f}M | {r['top1_k2']*100:.1f}% | {r['top3_k2']*100:.1f}% | "
            f"{r['ungated_saved']:.0f}/{r['ungated_wrong']:.0f} | {tau} | {r['gated_saved']:.1f}/{r['gated_wrong']:.1f} | "
            f"{r['gated_precision']*100:.0f}% | {r['wall_s'] or 0:.1f} | {r['load_s'] or 0:.1f} | {gpu} | {r['py_s'] or 0:.2f} |"
        )
    md = "\n".join(lines)
    print(md)
    if out_md:
        open(out_md, "w", encoding="utf-8").write(md + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
