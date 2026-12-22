import json, os, sys
sys.path.insert(0, "/content")
import analyze

FOLDER = "/content/out_fast"
TIMING = "/content/out_fast/timings.json"
models = analyze.load(FOLDER)
timings = {}
if os.path.exists(TIMING):
    tj = json.load(open(TIMING))
    timings = {t["model"]: t for t in tj.get("timings", [])}
    summary = tj.get("summary", {})
else:
    summary = {}

rows = []
for name, m in models.items():
    seqs = m["seqs"]
    acc = analyze.accuracy(seqs)
    tau65, g65 = analyze.gate_for_precision(seqs, target=0.65)
    tau75, g75 = analyze.gate_for_precision(seqs, target=0.75)
    ung = analyze.simulate(seqs, 5, 0.0)
    fl_ungated = analyze.flicker_at_tau(seqs, tau=0.0)
    fl_gated = analyze.flicker_at_tau(seqs, tau=tau65) if tau65 is not None else None
    t = timings.get(name, {})
    rows.append({
        "model": name,
        "params_m": round(m["params"] / 1e6, 1),
        "top1_k0": round(acc[0][0], 4),
        "top1_k1": round(acc[1][0], 4),
        "top1_k2": round(acc[2][0], 4),
        "top1_k3": round(acc[3][0], 4),
        "top3_k2": round(acc[2][1], 4),
        "ungated_saved": round(ung["saved"], 1),
        "ungated_wrong": round(ung["wrong"], 1),
        "gate65_tau": tau65,
        "gate65_saved": round(g65["saved"], 1),
        "gate65_wrong": round(g65["wrong"], 1),
        "gate65_precision": round(g65["precision"], 3),
        "gate75_tau": tau75,
        "gate75_saved": round(g75["saved"], 1),
        "gate75_wrong": round(g75["wrong"], 1),
        "gate75_precision": round(g75["precision"], 3),
        "flicker_ungated": round(fl_ungated, 1),
        "flicker_gated": round(fl_gated, 1) if fl_gated is not None else None,
        "timing": t,
    })
rows.sort(key=lambda r: (-r["gate65_saved"], r["params_m"]))
out = {"summary": summary, "rows": rows}
json.dump(out, open("/content/results_summary.json", "w"), indent=1)

# markdown main table
lines = []
lines.append("| model | params | top1@k2 | top3@k2 | ungated saved/wrong | gate65 tau | gate65 saved/wrong | prec | wall s | load s | GPU s | Python s |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    tt = r["timing"]
    tau = "-" if r["gate65_tau"] is None else f"{r['gate65_tau']:.2f}"
    lines.append(
        f"| {r['model']} | {r['params_m']:.0f}M | {r['top1_k2']*100:.1f}% | {r['top3_k2']*100:.1f}% | "
        f"{r['ungated_saved']:.0f}/{r['ungated_wrong']:.0f} | {tau} | {r['gate65_saved']:.1f}/{r['gate65_wrong']:.1f} | "
        f"{r['gate65_precision']*100:.0f}% | {tt.get('wall_s',0):.1f} | {tt.get('load_s',0):.1f} | "
        f"{tt.get('gpu_total_s',0):.1f} | {tt.get('python_overhead_s',0):.2f} |"
    )
open("/content/results_report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("wrote", len(rows), "rows; summary:", json.dumps(summary))
for r in rows[:12]:
    print(f"{r['model']:55s} top1k2={r['top1_k2']*100:4.1f} gate65={r['gate65_saved']:5.1f}/{r['gate65_wrong']:4.1f} wall={r['timing'].get('wall_s',0):5.1f}")
