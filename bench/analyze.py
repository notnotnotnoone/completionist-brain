"""Turns the lab's raw predictions into the five tests. Pure Python; reads every *.jsonl in a folder."""
import glob, json, os, statistics, sys
from collections import defaultdict

SETS = ("formal", "casual", "email", "human")


def load(folder):
    models = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        meta, seqs, cur = None, [], None
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["type"] == "meta":
                meta = r
                continue
            if r["k"] == 0:
                cur = {"set": r["set"], "word": r["word"], "steps": []}
                seqs.append(cur)
            cur["steps"].append(r)
        if meta and seqs:
            models[meta["model"]] = {"params": meta["params"], "seqs": seqs}
    return models


def top(step, n=1):
    return [(w, c) for w, c, _ in step["preds"][:n]]


def accuracy(seqs, min_len=5):
    """Test 1: right word in top-1 / top-3 at k = 0..3 typed letters, for words of min_len+ letters."""
    out = {}
    for k in range(4):
        n = h1 = h3 = 0
        for s in seqs:
            if len(s["word"]) < min_len or k >= len(s["steps"]):
                continue
            n += 1
            ws = [w for w, _ in top(s["steps"][k], 3)]
            t = s["word"].lower()
            h1 += bool(ws[:1] == [t])
            h3 += t in ws
        out[k] = (h1 / n if n else 0, h3 / n if n else 0, n)
    return out


def simulate(seqs, min_len=5, tau=0.0, min_saving=1):
    """Test 2/3: show the top-1 word when it is long enough, saves enough and is confident enough; accept if right."""
    saved = wrong = right_shown = accepted = 0
    for s in seqs:
        t = s["word"].lower()
        for k, st in enumerate(s["steps"]):
            ps = top(st, 1)
            if not ps:
                continue
            w, c = ps[0]
            if len(w) < min_len or c < tau or len(w) - k - 1 < min_saving:
                continue
            if w == t:
                saved += len(t) - k - 1
                right_shown += 1
                accepted += 1
                break
            wrong += 1
    n = len(seqs)
    shown = right_shown + wrong
    return {"saved": saved / n * 100, "wrong": wrong / n * 100, "shown": shown / n * 100,
            "precision": right_shown / shown if shown else 0, "accepted": accepted / n * 100}


def gate_for_precision(seqs, target=0.65, min_len=5):
    # Fine grid: 0.05 .. 0.99 in 0.01 steps (no coarse 0.1 quantisation jumps).
    for i in range(95):
        tau = round(0.05 + 0.01 * i, 2)
        r = simulate(seqs, min_len, tau)
        if r["shown"] >= 3 and r["precision"] >= target:
            return tau, r
    return None, simulate(seqs, min_len, 0.99)


def flicker_at_tau(seqs, tau=0.0, min_len=5):
    """Mid-word screen changes per 100 words after applying confidence gate `tau`."""
    changes = 0
    for s in seqs:
        prev = None
        for st in s["steps"]:
            ps = top(st, 1)
            show = ps[0][0] if ps and len(ps[0][0]) >= min_len and ps[0][1] >= tau else None
            changes += show != prev
            prev = show
    return changes / max(1, len(seqs)) * 100


def flicker(seqs, min_len=5, tau=0.0, keep=0.25):
    """Test 5: how often what is on screen changes between keystrokes of one word, raw vs sticky."""
    raw = flicker_at_tau(seqs, tau=tau, min_len=min_len)
    sticky = 0
    for s in seqs:
        prev = None
        for st in s["steps"]:
            preds = {w: c for w, c, _ in st["preds"]}
            ps = top(st, 1)
            show = ps[0][0] if ps and len(ps[0][0]) >= min_len and ps[0][1] >= tau else None
            if prev is not None and preds.get(prev, 0) >= keep:
                cur = prev
            else:
                cur = show
            sticky += cur != prev
            prev = cur
    sticky = sticky / max(1, len(seqs)) * 100
    return raw, sticky


def pct(x):
    return f"{x * 100:4.1f}"


def main(folder):
    models = load(folder)
    order = sorted(models, key=lambda m: (models[m]["params"], m))
    print(f"# Results: {len(order)} models, {len(next(iter(models.values()))['seqs'])} target words each\n")

    print("## Test 1. Right word in top-1 / top-3, words of 5+ letters, by letters typed (all sets pooled)\n")
    print("| model | params | k=0 top1/top3 | k=1 | k=2 | k=3 |")
    print("|---|---|---|---|---|---|")
    for m in order:
        a = accuracy(models[m]["seqs"])
        cells = " | ".join(f"{pct(a[k][0])} / {pct(a[k][1])}" for k in range(4))
        print(f"| {m} | {models[m]['params']/1e6:.0f}M | {cells} |")

    print("\n## Test 1b. Top-1 after 2 letters, by text type (words of 5+ letters)\n")
    print("| model | " + " | ".join(SETS) + " |")
    print("|---|" + "---|" * len(SETS))
    for m in order:
        cells = []
        for st in SETS:
            sub = [s for s in models[m]["seqs"] if s["set"] == st]
            cells.append(pct(accuracy(sub)[2][0]) if sub else "-")
        print(f"| {m} | " + " | ".join(cells) + " |")

    print("\n## Test 2. Length cutoff (no confidence gate). Per 100 words: keystrokes saved (net of Tab) / wrong suggestions shown\n")
    cuts = [(1, "none"), (4, "4+"), (5, "5+"), (6, "6+"), (7, "7+")]
    print("| model | " + " | ".join(c for _, c in cuts) + " |")
    print("|---|" + "---|" * len(cuts))
    for m in order:
        cells = []
        for L, _ in cuts:
            r = simulate(models[m]["seqs"], L)
            cells.append(f"{r['saved']:.0f} / {r['wrong']:.0f}")
        print(f"| {m} | " + " | ".join(cells) + " |")

    print("\n## Test 3. Confidence gate for trust: lowest cutoff where a shown suggestion is right 75% of the time (5+ letter words)\n")
    print("| model | cutoff | keystrokes saved /100 words | wrong shown /100 | right shown /100 | precision |")
    print("|---|---|---|---|---|---|")
    for m in order:
        tau, r = gate_for_precision(models[m]["seqs"])
        t = f"{tau:.2f}" if tau is not None else "never reached"
        print(f"| {m} | {t} | {r['saved']:.0f} | {r['wrong']:.0f} | {r['accepted']:.0f} | {pct(r['precision'])}% |")

    print("\n## Test 4. Speed on the Colab T4 (relative only: dominated by Python and kernel-launch overhead)\n")
    print("| model | params | median ms | p95 ms |")
    print("|---|---|---|---|")
    for m in order:
        ms = sorted(st["ms"] for s in models[m]["seqs"] for st in s["steps"])
        print(f"| {m} | {models[m]['params']/1e6:.0f}M | {statistics.median(ms):.0f} | {ms[int(len(ms)*0.95)]:.0f} |")

    print("\n## Test 5. Flicker: times what is on screen changes, per 100 words (5+ letters). Ungated = show the top guess whatever its confidence\n")
    print("| model | ungated | ungated + sticky | gated at 0.5 | gated + sticky |")
    print("|---|---|---|---|---|")
    for m in order:
        r0, s0 = flicker(models[m]["seqs"], tau=0.0, keep=0.1)
        r5, s5 = flicker(models[m]["seqs"], tau=0.5, keep=0.25)
        print(f"| {m} | {r0:.0f} | {s0:.0f} | {r5:.0f} | {s5:.0f} |")


if __name__ == "__main__":
    main(sys.argv[1])
