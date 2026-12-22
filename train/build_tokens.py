"""Tokenize a weighted sample of the cleaned corpora for each finalist's tokenizer.

Produces /content/data_processed/tokens/<slug>/<bucket>.npy (uint32 token arrays)
and a meta.json. Sampling is strided across each bucket's shuffled/ordered train file
so it spans the whole source, not just the first shard.
"""
import gzip
import json
import math
import os
import time
import numpy as np
from transformers import AutoTokenizer

CLEAN = "/content/data_processed/clean"
OUT = "/content/data_processed/tokens"
BUCKETS = ["wildchat", "casual", "oasst", "email", "tech"]
WEIGHTS = {"wildchat": 0.32, "casual": 0.13, "oasst": 0.20, "email": 0.15, "tech": 0.20}
BUDGET = int(os.environ.get("TRAIN_TOKEN_BUDGET", "8000000"))
VAL_PER_BUCKET = int(os.environ.get("VAL_TOKENS_PER_BUCKET", "100000"))
FINALISTS = [
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M"),
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"),
    ("qwen3-0.6b-base", "Qwen/Qwen3-0.6B-Base"),
    ("granite-4.0-h-350m-base", "ibm-granite/granite-4.0-h-350m-base"),
]


def alloc_quotas(budget, stats):
    est = {}
    for b in BUCKETS:
        st = next((s for s in stats if s.get("bucket") == b), None)
        chars = st["chars_train"] if st else 0
        est[b] = max(0.0, chars / 4.3)
    quotas = {b: budget * WEIGHTS[b] for b in BUCKETS}
    # water-fill: cap over-weight buckets to their estimated availability, redistribute the rest
    for _ in range(6):
        fixed = {}
        free = {}
        for b in BUCKETS:
            if quotas[b] >= est[b] * 0.95:
                fixed[b] = min(quotas[b], est[b])
            else:
                free[b] = WEIGHTS[b]
        rem = budget - sum(fixed.values())
        sw = sum(free.values())
        quotas = dict(fixed)
        for b, w in free.items():
            quotas[b] = rem * w / sw if sw else 0
    return {b: int(q) for b, q in quotas.items()}, {b: int(est[b]) for b in BUCKETS}


def tokenize_bucket(tok, path, target_tokens, stats_bucket, max_scan_tokens=None):
    eos = tok.eos_token_id if tok.eos_token_id is not None else (tok.pad_token_id or 0)
    docs_total = max(1, stats_bucket.get("docs_train", 1))
    # estimate average tokens/doc from a small prefix sample (first 128 lines)
    sample_texts = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 128:
                break
            sample_texts.append(json.loads(line)["text"][:6000])
    if not sample_texts:
        return np.zeros((0,), dtype=np.uint32), {"docs": 0}
    enc = tok(sample_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    avg_tok = sum(len(x) for x in enc) / len(sample_texts) + 1.0
    docs_needed = max(1, int(target_tokens / max(1.0, avg_tok) * 1.15))
    stride = max(1, docs_total // docs_needed)
    out = []
    n = 0
    docs = 0
    seen = 0
    batch = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            seen += 1
            if i % stride != 0:
                continue
            try:
                text = json.loads(line)["text"][:8000]
            except Exception:
                continue
            batch.append(text)
            if len(batch) >= 128:
                ids = tok(batch, add_special_tokens=False, return_attention_mask=False, truncation=True, max_length=2048)["input_ids"]
                for x in ids:
                    out.extend(x)
                    out.append(eos)
                    n += len(x) + 1
                    docs += 1
                batch = []
                if n >= target_tokens:
                    break
        if batch and n < target_tokens:
            ids = tok(batch, add_special_tokens=False, return_attention_mask=False, truncation=True, max_length=2048)["input_ids"]
            for x in ids:
                out.extend(x)
                out.append(eos)
                n += len(x) + 1
                docs += 1
    arr = np.asarray(out, dtype=np.uint32)
    return arr, {"target": target_tokens, "tokens": int(len(arr)), "docs": docs, "stride": stride,
                 "docs_total": docs_total, "avg_tok_est": round(avg_tok, 1)}


def main():
    stats = json.load(open("/content/data_processed/stats.json"))
    full_stats = []
    for st in stats:
        full_stats.append(st)
        if st.get("bucket") == "wildchat":
            full_stats.append({"bucket": "casual"}); full_stats.append({"bucket": "email"}); full_stats.append({"bucket": "tech"})
    # merge duplicate bucket entries for casual (stats has one casual now) - keep first per bucket
    merged = {}
    for st in stats:
        merged.setdefault(st["bucket"], st)
    merged["wildchat"] = next(s for s in stats if s["bucket"] == "wildchat")
    # wildchat stats includes all wildchat; buckets present in stats: wildchat, casual, oasst, email, tech
    mstats = [merged[b] for b in BUCKETS if b in merged]
    quotas, est = alloc_quotas(BUDGET, mstats)
    print("QUOTAS", json.dumps(quotas), "BUDGET", BUDGET, "EST", json.dumps(est), flush=True)

    for slug, model in FINALISTS:
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        tok.pad_token = tok.pad_token or tok.eos_token
        d = os.path.join(OUT, slug)
        os.makedirs(d, exist_ok=True)
        meta = {"model": model, "slug": slug, "budget": BUDGET, "buckets": {}}
        for b in BUCKETS:
            tr_path = os.path.join(CLEAN, f"{b}_train.jsonl.gz")
            va_path = os.path.join(CLEAN, f"{b}_val.jsonl.gz")
            st = merged.get(b, {})
            arr, info = tokenize_bucket(tok, tr_path, quotas[b], st)
            np.save(os.path.join(d, f"{b}.npy"), arr)
            # validation array (small, random strided sample)
            vinfo = {}
            if os.path.exists(va_path):
                vdocs = st.get("docs_val", 1)
                # target VAL_PER_BUCKET tokens, stride via loose estimate
                varr, vinfo = tokenize_bucket(tok, va_path, VAL_PER_BUCKET, {"docs_train": max(1, vdocs)}, max_scan_tokens=None)
                np.save(os.path.join(d, f"{b}_val.npy"), varr)
            meta["buckets"][b] = {**info, "val": vinfo}
            print(f"TOKENS {slug} {b}: train={info['tokens']} (docs={info['docs']}, stride={info['stride']}) val={vinfo.get('tokens',0)}", flush=True)
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
        print(f"TOKENS_DONE {slug} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
