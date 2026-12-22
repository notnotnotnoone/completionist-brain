"""LoRA fine-tune the four Stage 1b finalists on the cleaned human-text mixture.

Runs one model per outer loop; saves a merged HF checkpoint + tokenizer under
/content/finetuned/<slug>/ and a training_meta.json. Safe to re-run: existing
finished checkpoints are skipped unless RETRAIN=1.
"""
import gc
import json
import math
import os
import time
import traceback

import numpy as np
import torch

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

FINALISTS = [
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M"),
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B"),
    ("qwen3-0.6b-base", "Qwen/Qwen3-0.6B-Base"),
    ("granite-4.0-h-350m-base", "ibm-granite/granite-4.0-h-350m-base"),
]
BUCKETS = ["wildchat", "casual", "oasst", "email", "tech"]
MIX = np.array([0.32, 0.13, 0.20, 0.15, 0.20], dtype=np.float64)
TOKENS_DIR = "/content/data_processed/tokens"
OUT_ROOT = "/content/finetuned"
SEQ_LEN = int(os.environ.get("SEQ_LEN", "128"))
BATCH = int(os.environ.get("BATCH", "16"))
TRAIN_TOKENS = int(os.environ.get("TRAIN_TOKENS", "8000000"))
LR = float(os.environ.get("LR", "2e-4"))
LORA_R = int(os.environ.get("LORA_R", "32"))
RETRAIN = os.environ.get("RETRAIN", "0") == "1"
ONLY = [x.strip() for x in os.environ.get("ONLY", "").split(",") if x.strip()]
_CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else (9, 0)
USE_BF16 = _CAP[0] >= 8
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
print(f"GPU cap={_CAP} amp={AMP_DTYPE}", flush=True)


def load_model(name, dtype=None):
    dtype = dtype or AMP_DTYPE
    kw = dict(dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True)
    try:
        return AutoModelForCausalLM.from_pretrained(name, use_safetensors=True, **kw)
    except Exception:
        return AutoModelForCausalLM.from_pretrained(name, use_safetensors=False, **kw)


def load_arrays(slug):
    d = os.path.join(TOKENS_DIR, slug)
    train, val = {}, {}
    for b in BUCKETS:
        p = os.path.join(d, b + ".npy")
        if os.path.exists(p):
            arr = np.load(p)
            if len(arr) > SEQ_LEN + 1:
                train[b] = arr.astype(np.int64)
        vp = os.path.join(d, b + "_val.npy")
        if os.path.exists(vp):
            arr = np.load(vp)
            if len(arr) > SEQ_LEN + 1:
                val[b] = arr.astype(np.int64)
    return train, val


def batch_from_arrays(rng, arrays, weights, batch=BATCH, seq_len=SEQ_LEN):
    names = list(arrays.keys())
    w = np.array([weights[b] for b in names], dtype=np.float64)
    w = w / w.sum()
    ids = np.empty((batch, seq_len), dtype=np.int64)
    for i in range(batch):
        bi = int(rng.choice(len(names), p=w))
        arr = arrays[names[bi]]
        start = int(rng.integers(0, len(arr) - seq_len))
        ids[i] = arr[start:start + seq_len]
    return torch.from_numpy(ids).cuda()


def eval_loss(model, rng, val, weights, n_batches=16):
    model.eval()
    tot = 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=AMP_DTYPE):
        for _ in range(n_batches):
            x = batch_from_arrays(rng, val, weights)
            out = model(input_ids=x, labels=x, use_cache=False)
            tot += float(out.loss.item())
    model.train()
    return tot / n_batches


def train_one(slug, model_name):
    out_dir = os.path.join(OUT_ROOT, slug)
    done_meta = os.path.join(out_dir, "training_meta.json")
    if os.path.exists(done_meta) and os.path.exists(os.path.join(out_dir, "config.json")) and not RETRAIN:
        meta = json.load(open(done_meta))
        if meta.get("status") == "ok":
            print(f"SKIP {slug}: already trained", flush=True)
            return meta

    t0 = time.perf_counter()
    meta = {"slug": slug, "model": model_name, "status": "started", "train_tokens_target": TRAIN_TOKENS,
            "seq_len": SEQ_LEN, "batch": BATCH, "lr": LR, "lora_r": LORA_R}
    try:
        from peft import LoraConfig, get_peft_model
        os.makedirs(out_dir, exist_ok=True)
        train_arr, val_arr = load_arrays(slug)
        print(f"START {slug}: train buckets { {k: len(v) for k, v in train_arr.items()} }", flush=True)
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = load_model(model_name)
        model = model.to("cuda")
        model.config.use_cache = False
        lcfg = LoraConfig(task_type="CAUSAL_LM", r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05,
                          target_modules="all-linear", bias="none")
        model = get_peft_model(model, lcfg)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in params)
        meta["trainable_params"] = n_trainable
        print(f"{slug}: trainable params {n_trainable/1e6:.2f}M", flush=True)

        steps = max(1, TRAIN_TOKENS // (BATCH * SEQ_LEN))
        warmup = max(10, int(steps * 0.05))
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda", enabled=not USE_BF16)
        rng = np.random.default_rng(1234)
        # weights for buckets actually present
        w = {b: float(MIX[i]) for i, b in enumerate(BUCKETS)}
        for subset in (train_arr, val_arr):
            miss = sum(w[b] for b in w if b not in subset)
            for b in list(w):
                if b in subset:
                    w[b] += miss * w[b] / max(1e-9, sum(w[x] for x in subset if x in w)) if miss else 0
        print(f"{slug}: steps={steps} warmup={warmup}", flush=True)

        base_val = eval_loss(model, np.random.default_rng(7), val_arr, w) if val_arr else None
        meta["val_loss_before"] = base_val
        print(f"{slug}: base val loss {base_val}", flush=True)

        loss_hist = []
        t_log = time.perf_counter()
        running = 0.0
        run_n = 0
        for step in range(steps):
            # linear warmup then cosine to 10%
            if step < warmup:
                lr_now = LR * (step + 1) / warmup
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr_now = LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = lr_now
            x = batch_from_arrays(rng, train_arr, w)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                out = model(input_ids=x, labels=x, use_cache=False)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            running += float(loss.item())
            run_n += 1
            if (step + 1) % 100 == 0 or step == steps - 1:
                avg = running / run_n
                loss_hist.append([step + 1, round(avg, 4)])
                dt = time.perf_counter() - t_log
                print(f"{slug}: step {step+1}/{steps} loss {avg:.4f} lr {lr_now:.2e} {dt:.0f}s elapsed", flush=True)
                running = 0.0
                run_n = 0
                t_log = time.perf_counter()
                meta["loss_history"] = loss_hist[-50:]
                json.dump(meta, open(done_meta, "w"), indent=1)
                if step == steps - 1:
                    break
        meta["val_loss_after"] = eval_loss(model, np.random.default_rng(7), val_arr, w) if val_arr else None
        print(f"{slug}: finetuned val loss {meta['val_loss_after']}", flush=True)
        meta["loss_history"] = loss_hist[-100:]

        # merge LoRA and save a standard HF checkpoint for fastlab evaluation
        model.eval()
        merged = model.merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(out_dir, safe_serialization=True)
        tok.save_pretrained(out_dir)
        meta["status"] = "ok"
        meta["seconds"] = round(time.perf_counter() - t0, 1)
        meta["tokens_seen"] = steps * BATCH * SEQ_LEN
        json.dump(meta, open(done_meta, "w"), indent=1)
        print(f"DONE {slug} in {meta['seconds']}s val {meta['val_loss_before']} -> {meta['val_loss_after']}", flush=True)
        del merged, model, opt
        gc.collect()
        torch.cuda.empty_cache()
        return meta
    except Exception as e:
        meta["status"] = "error"
        meta["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        meta["trace"] = traceback.format_exc()[-2000:]
        meta["seconds"] = round(time.perf_counter() - t0, 1)
        os.makedirs(OUT_ROOT, exist_ok=True)
        json.dump(meta, open(os.path.join(OUT_ROOT, f"{slug}_error.json"), "w"), indent=1)
        print(f"ERROR {slug}: {meta['error']}", flush=True)
        print(meta["trace"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return meta


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    results = []
    for slug, name in FINALISTS:
        if ONLY and slug not in ONLY:
            continue
        r = train_one(slug, name)
        results.append(r)
        json.dump(results, open(os.path.join(OUT_ROOT, "training_run.json"), "w"), indent=1)
    print("ALL_TRAINING_ATTEMPTS_DONE " + json.dumps([{k: r.get(k) for k in ("slug", "status", "val_loss_before", "val_loss_after", "seconds", "error")} for r in results]), flush=True)


if __name__ == "__main__":
    main()
