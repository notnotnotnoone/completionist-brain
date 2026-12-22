"""The 4.7 MB specialized next-word LSTM (youcoded/next-word-english), scored ALONE (no n-gram blend), same targets as lab.py."""
import json, math, re, struct, sys, time
import numpy as np
sys.path.insert(0, "/content")
import lab
from huggingface_hub import hf_hub_download

SENT_END = re.compile(r"[.!?]")


def load(path):
    b = open(path, "rb").read()
    assert b[:8] == b"SWKBNWP1"
    ver, dtype, V, D, H, wb, lam, off = struct.unpack("<6I2f", b[8:40])
    words = b[40:40 + wb].decode().split("\n")
    at = 40 + (wb + 15) // 16 * 16
    def mat(rows, cols):
        nonlocal at
        q = np.frombuffer(b, np.int8, rows * cols, at).reshape(rows, cols)
        at += (rows * cols + 15) // 16 * 16
        s = np.frombuffer(b, np.float32, rows, at); at += rows * 4
        return q * s[:, None]
    emb = mat(V, D)
    out_bias = np.frombuffer(b, np.float32, V, at); at += V * 4
    wih, whh = mat(4 * H, D), mat(4 * H, D)
    bias = np.frombuffer(b, np.float32, 4 * H, at); at += 4 * H * 4
    proj = mat(D, H)
    return dict(words=words, emb=emb, out_bias=out_bias, wih=wih, whh=whh, bias=bias, proj=proj, H=H, D=D)


def dist(m, sentence_words):
    sig = lambda x: 1 / (1 + np.exp(-x))
    index = m["index"]
    h, c = np.zeros(m["D"]), np.zeros(m["H"])
    for t in [1] + [index.get(w, 0) for w in sentence_words[-20:]]:
        g = m["wih"] @ m["emb"][t] + m["whh"] @ h + m["bias"]
        i, f, cand, o = np.split(g, 4)
        c = sig(f) * c + sig(i) * np.tanh(cand)
        h = m["proj"] @ (sig(o) * np.tanh(c))
    logits = (m["emb"] @ h + m["out_bias"])[3:]
    p = np.exp(logits - logits.max())
    return p / p.sum()


def run(per_set=150, name="youcoded/next-word-english"):
    path = hf_hub_download("youcoded/next-word-english", "en.nwp.bin", local_dir="/content/yc")
    m = load(path)
    words = m["words"]
    m["index"] = {w: i + 3 for i, w in enumerate(words)}
    order = sorted(range(len(words)), key=lambda i: words[i])
    sw = [words[i] for i in order]
    from bisect import bisect_left
    targets = lab.make_targets()
    counts, sel = {}, []
    for t in targets:
        counts[t["set"]] = counts.get(t["set"], 0) + 1
        if counts[t["set"]] <= per_set:
            sel.append(t)
    out = f"/content/out/{name.replace('/', '__')}.jsonl"
    with open(out, "w") as f:
        f.write(json.dumps({"type": "meta", "model": name, "params": 4_300_000}) + "\n")
        for t in sel:
            sent = SENT_END.split(t["ctx"])[-1]
            sw_words = re.findall(r"[a-z]+", sent.lower())  # apostrophes and digits are not in this model's alphabet
            w = t["word"]
            for k in range(0, min(lab.KMAX, len(w) - 1) + 1):
                t0 = time.perf_counter()
                p = dist(m, sw_words)
                pre = w[:k].lower()
                lo = bisect_left(sw, pre)
                hi = bisect_left(sw, pre + "\U0010ffff", lo)
                idx = [order[j] for j in range(lo, hi) if sw[j] != pre]
                probs = p[idx]
                tot = probs.sum() or 1e-30
                top = np.argsort(-probs)[:5]
                ms = (time.perf_counter() - t0) * 1000
                f.write(json.dumps({"type": "q", "model": name, "set": t["set"], "word": w, "k": k, "ms": round(ms, 1),
                                    "preds": [(words[idx[j]], round(float(probs[j] / tot), 4), round(float(probs[j]), 5)) for j in top]}) + "\n")
    return out
