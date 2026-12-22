"""Strict equivalence test for FastLab batched/cached path vs unbatched single-row forwards.

Runs on specifically the modern hybrid models:
  LiquidAI/LFM2.5-350M-Base, Qwen/Qwen3.5-0.8B-Base
(plus optional others passed on argv).

Checks:
  1. Prefill logits: batched prefill (from FastLab's benchmark path) vs single-row forward no-cache.
  2. First decode step logits after root expansion + beam cache repeat: batched cached forward vs
     single-row full-sequence forward (context + first token) no-cache.
  3. End-to-end top-5 predictions on a subset of targets: FastLab batched beam vs unbatched
     reference beam (one single-row forward per hypothesis/step, no cache, no padding).
"""
import json
import math
import os
import sys

sys.path.insert(0, "/content")
import torch

import fastlab
import analyze


def logadd(a, b):
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def single_logits(lab, ids):
    with torch.no_grad():
        inp = torch.tensor([ids], dtype=torch.long, device=lab.device)
        out = lab.model(input_ids=inp, use_cache=False)
        return out.logits[0, -1, :].float()


def single_predict(lab, ctx, prefix, topn=5):
    """Unbatched reference: identical beam semantics to old lab.Lab.predict, single-row forwards."""
    ctx_ids = lab.encode_ctx(ctx)
    lp = torch.log_softmax(single_logits(lab, ctx_ids), dim=-1)
    rem0 = " " + prefix
    allow = lab.allowed(rem0)
    if allow is None or len(allow) == 0:
        return []
    kk = min(fastlab.BEAM, len(allow))
    vals, inds = torch.topk(lp[allow], kk)
    cand = []
    for v, j in zip(vals.tolist(), inds.tolist()):
        tid = int(allow[j])
        s = lab.strs[tid]
        nr = "" if s.startswith(rem0) else rem0[len(s):]
        cand.append((v, tid, s, nr))
    cand.sort(key=lambda c: -c[0])
    cand = cand[:fastlab.BEAM]
    hyps = [{"text": c[2], "score": c[0], "rem": c[3], "toks": [c[1]]} for c in cand]
    finished = {}

    def add_finished(logits, hyps_):
        pbl = torch.logsumexp(
            (logits - torch.logsumexp(logits, dim=-1, keepdim=True))[lab.bmask], dim=-1
        ).item()
        for h in hyps_:
            if h["rem"] == "" and h["text"].strip():
                w = h["text"].strip().lower()
                s = h["score"] + pbl
                finished[w] = logadd(finished[w], s) if w in finished else s

    # step 0: root boundary logits, no finished possible (rem starts with space)
    # expand root to first token already done; forward each hyp to get logits after T1
    for step in range(1, fastlab.STEPS + 1):
        # logits for each hyp after its tokens
        logits_list = []
        for h in hyps:
            lg = single_logits(lab, ctx_ids + h["toks"])
            logits_list.append(lg)
        # record finished at this step (using logits after current tokens)
        for h, lg in zip(hyps, logits_list):
            if h["rem"] == "" and h["text"].strip():
                lsm = torch.log_softmax(lg, dim=-1)
                pbl = torch.logsumexp(lsm[lab.bmask], dim=-1).item()
                w = h["text"].strip().lower()
                s = h["score"] + pbl
                finished[w] = logadd(finished[w], s) if w in finished else s
        if step == fastlab.STEPS:
            break
        # expand candidates from all hyps
        cands = []
        for hi, (h, lg) in enumerate(zip(hyps, logits_list)):
            lsm = torch.log_softmax(lg, dim=-1)
            if h["rem"] == "":
                K = min(fastlab.BEAM, len(lab.cont_ids))
                vals, inds = torch.topk(lsm[lab.cont_ids], K)
                for v, j in zip(vals.tolist(), inds.tolist()):
                    tid = int(lab.cont_ids[j])
                    s = lab.strs[tid]
                    cands.append((h["score"] + v, h["text"] + s, "", h["toks"] + [tid]))
            else:
                allow = lab.allowed(h["rem"])
                if allow is None or len(allow) == 0:
                    continue
                K = min(fastlab.BEAM, len(allow))
                vals, inds = torch.topk(lsm[allow], K)
                for v, j in zip(vals.tolist(), inds.tolist()):
                    tid = int(allow[j])
                    s = lab.strs[tid]
                    nr = "" if s.startswith(h["rem"]) else h["rem"][len(s):]
                    cands.append((h["score"] + v, h["text"] + s, nr, h["toks"] + [tid]))
        cands.sort(key=lambda c: -c[0])
        cands = cands[:fastlab.BEAM]
        hyps = [{"score": c[0], "text": c[1], "rem": c[2], "toks": c[3]} for c in cands]
    pl = prefix.lower()
    fin = {w: v for w, v in finished.items() if w.startswith(pl) and w != pl}
    tot = sum(math.exp(v) for v in fin.values()) or 1e-30
    ranked = sorted(fin.items(), key=lambda kv: -kv[1])[:topn]
    return [(w, round(math.exp(v) / tot, 4)) for w, v in ranked]


def check_model(name, targets):
    print("\n=====", name, "=====", flush=True)
    lab = fastlab.FastLab(name)
    print("needs_unpadded_prefill =", getattr(lab, "needs_unpadded_prefill", None), "bos=", lab.bos, flush=True)

    # pick diverse targets by token length: shortest, median, long-ish, plus first
    encoded_lens = [len(lab.encode_ctx(t["ctx"])) for t in targets]
    order = sorted(range(len(targets)), key=lambda i: encoded_lens[i])
    picks = [order[0], order[len(order) // 4], order[len(order) // 2], order[-1]]
    picks = list(dict.fromkeys(picks))
    subset = [targets[i] for i in picks]
    print("subset token lens:", [len(lab.encode_ctx(t["ctx"])) for t in subset], flush=True)

    res, timing = lab.benchmark(subset, debug_capture=True)

    # 1. prefill logits equivalence
    max_pref_diff = 0.0
    pref_argmax_ok = 0
    pref_total = 0
    for rec in lab.debug:
        if rec["kind"] != "prefill":
            continue
        for r, ti in enumerate(rec["chunk_tis"]):
            ids = lab.encode_ctx(subset[ti]["ctx"])
            ref = single_logits(lab, ids).cpu()
            got = rec["logits"][r]
            d = (ref - got).abs().max().item()
            max_pref_diff = max(max_pref_diff, d)
            pref_argmax_ok += int(int(ref.argmax()) == int(got.argmax()))
            pref_total += 1
    print(f"prefill: max_abs_diff={max_pref_diff:.4g}, argmax_match={pref_argmax_ok}/{pref_total}", flush=True)

    # 2. first decode logits equivalence
    max_dec_diff = 0.0
    dec_argmax_ok = 0
    dec_total = 0
    for rec in lab.debug:
        if rec["kind"] != "decode1":
            continue
        chunk_tis = rec["chunk_tis"]
        q_specs = rec["q_specs"]
        toks = rec["tokens"].tolist()
        logits = rec["logits"]
        for qi, (r_local, k) in enumerate(q_specs):
            ti = chunk_tis[r_local]
            ctx_ids = lab.encode_ctx(subset[ti]["ctx"])
            for b in range(fastlab.BEAM):
                row = qi * fastlab.BEAM + b
                tid = toks[row]
                ref = single_logits(lab, ctx_ids + [tid]).cpu()
                got = logits[row]
                d = (ref - got).abs().max().item()
                max_dec_diff = max(max_dec_diff, d)
                dec_argmax_ok += int(int(ref.argmax()) == int(got.argmax()))
                dec_total += 1
    print(f"decode1: max_abs_diff={max_dec_diff:.4g}, argmax_match={dec_argmax_ok}/{dec_total}", flush=True)

    # 3. end-to-end top5 predictions vs unbatched reference beam on first two targets
    for ti in range(min(2, len(subset))):
        t = subset[ti]
        for k in range(0, min(fastlab.KMAX, len(t["word"]) - 1) + 1):
            got = res[(ti, k)]["preds"]
            got_pairs = [(w, round(p, 4)) for w, p, _ in got[:fastlab.TOPN]]
            ref_pairs = single_predict(lab, t["ctx"], t["word"][:k], topn=fastlab.TOPN)
            ok = [w for w, _ in got_pairs] == [w for w, _ in ref_pairs]
            if not ok:
                print("MISMATCH", ti, t["word"], k, "fast=", got_pairs, "ref=", ref_pairs, flush=True)
    print("end-to-end top5 checked for 2 targets × all k", flush=True)
    return {
        "model": name,
        "needs_unpadded_prefill": getattr(lab, "needs_unpadded_prefill", None),
        "prefill_max_abs_diff": max_pref_diff,
        "prefill_argmax_match": f"{pref_argmax_ok}/{pref_total}",
        "decode1_max_abs_diff": max_dec_diff,
        "decode1_argmax_match": f"{dec_argmax_ok}/{dec_total}",
    }


def main():
    names = [m.strip() for m in os.environ.get("VERIFY_MODELS", "").split(",") if m.strip()]
    if not names:
        names = ["LiquidAI/LFM2.5-350M-Base", "Qwen/Qwen3.5-0.8B-Base"]
    targets = json.load(open("/content/targets.json", encoding="utf-8"))
    out = []
    for n in names:
        try:
            out.append(check_model(n, targets))
        except Exception as e:
            import traceback
            traceback.print_exc()
            out.append({"model": n, "error": f"{type(e).__name__}: {e}"})
    print("\nVERIFY_SUMMARY", json.dumps(out))


if __name__ == "__main__":
    main()
