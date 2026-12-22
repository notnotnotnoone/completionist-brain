"""Throwaway word-prediction lab. Runs on a Colab GPU. Public text only; nothing here reads anyone's typing.

For each target word in public text, and for k = 0..4 typed letters, ask a model "what word are you typing?"
given the text before it. Records the top candidates, their conditional probability and the latency.

Candidates come from prefix-constrained beam search over the model's own tokens (so a half-typed word is handled
without token-boundary damage), and each finished word is scored with the probability that the word ENDS there.
"""
import json, math, os, random, re, time

OUT = "/content/out"
TARGETS = "/content/targets.json"
KMAX = 4
BEAM = 12
CTX_TOKENS = 64
STEPS = 4
WORD_RE = re.compile(r"(?<= )[A-Za-z]{3,}(?![A-Za-z'\-])")


# ---------- data ----------
def _detok(t):
    t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    t = re.sub(r" ([.,;:!?%)\]])", r"\1", t)
    t = re.sub(r"([(\[]) ", r"\1", t)
    t = t.replace(" 's", "'s").replace(" n't", "n't").replace(" 're", "'re").replace(" 've", "'ve").replace(" 'll", "'ll").replace(" 'd", "'d").replace(" 'm", "'m")
    t = t.replace(" \" ", " \"").replace("`` ", "\"").replace(" ''", "\"")
    return t.strip()


def load_sets():
    from datasets import load_dataset
    sets = {}
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        sets["formal"] = [_detok(t) for t in ds["text"] if len(t) > 250 and not t.startswith(" =")]
    except Exception as e:
        print("formal set failed:", repr(e)[:200])
    try:
        ds = load_dataset("Yelp/yelp_review_full", split="test", streaming=True)
        paras = []
        for r in ds:
            for line in r["text"].replace("\\n", "\n").split("\n"):
                line = line.strip()
                if 150 < len(line) < 900:
                    paras.append(line)
            if len(paras) > 4000:
                break
        sets["casual"] = paras
    except Exception as e:
        print("casual set failed:", repr(e)[:200])
    try:
        ds = load_dataset("snoop2head/enron_aeslc_emails", split="train", streaming=True)
        paras = []
        for r in ds:
            body = r["text"].split("\n\n", 1)[-1]
            for para in body.split("\n\n"):
                para = " ".join(para.split())
                if 150 < len(para) < 900 and ">" not in para and "http" not in para and "@" not in para and "Original Message" not in para:
                    paras.append(para)
            if len(paras) > 4000:
                break
        sets["email"] = paras
    except Exception as e:
        print("email set failed:", repr(e)[:200])
    try:
        ds = load_dataset("OpenAssistant/oasst1", split="validation")
        paras = []
        for r in ds:
            if r.get("lang") == "en":
                for p in r["text"].split("\n\n"):
                    p = p.strip()
                    if 150 < len(p) < 900 and "\n" not in p and "```" not in p:
                        paras.append(p)
        sets["human"] = paras
    except Exception as e:
        print("human set failed:", repr(e)[:200])
    return sets


def make_targets(per_set=400, seed=7):
    if os.path.exists(TARGETS):
        return json.load(open(TARGETS))
    rng = random.Random(seed)
    out = []
    for name, paras in load_sets().items():
        rng.shuffle(paras)
        n = 0
        for p in paras:
            spots = [m for m in WORD_RE.finditer(p) if len(re.findall(r"[A-Za-z']+", p[: m.start()])) >= 4]
            rng.shuffle(spots)
            for m in spots[:2]:
                ctx = p[: m.start()]
                if len(ctx) > 500:
                    cut = ctx.find(" ", len(ctx) - 500)
                    ctx = ctx[cut + 1:] if cut >= 0 else ctx[-500:]
                out.append({"set": name, "ctx": ctx.rstrip(" "), "word": m.group()})
                n += 1
            if n >= per_set:
                break
        print(name, "targets:", n)
    json.dump(out, open(TARGETS, "w"))
    return out


# ---------- model-side ----------
class Lab:
    def __init__(self, name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, use_safetensors=True).cuda().eval()
        self.params = sum(p.numel() for p in self.model.parameters())
        n = self.model.get_output_embeddings().weight.shape[0]
        toks = self.tok.convert_ids_to_tokens(list(range(n)))
        strs = []
        for t in toks:
            t = "" if t is None else t
            strs.append(t.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n"))
        self.strs = strs
        special = set(self.tok.all_special_ids)
        self.sorted = sorted((s, i) for i, s in enumerate(strs) if s and i not in special)
        self.keys = [s for s, _ in self.sorted]
        self.by_str = {}
        for s, i in self.sorted:
            self.by_str.setdefault(s, []).append(i)
        alpha = lambda s: all(c.isalpha() or c == "'" for c in s)
        dev = "cuda"
        # tokens that continue a word (letters only, no leading space), tokens that start a word (space + letters)
        self.cont = torch.tensor([i for i, s in enumerate(strs) if s and i not in special and alpha(s)], device=dev)
        self.boundary = torch.tensor([i for i, s in enumerate(strs) if i in special and i == self.tok.eos_token_id or (s and not alpha(s[:1]) and s[:1] != "'")], device=dev)
        bm = torch.zeros(n, dtype=torch.bool, device=dev)
        bm[self.boundary] = True
        self.bmask = bm
        self._cache = {}
        self.cont_list = self.cont.tolist()
        self.bos = self.tok.bos_token_id if getattr(self.tok, "add_bos_token", False) else None

    def allowed(self, remaining):
        """Token ids that may come next while `remaining` of the typed prefix is still to be matched."""
        if not remaining:
            return self.cont
        if remaining in self._cache:
            return self._cache[remaining]
        ids = []
        lo = bisect_left(self.keys, remaining)
        hi = bisect_left(self.keys, remaining + "\U0010ffff", lo)
        for j in range(lo, hi):
            s, i = self.sorted[j]
            tail = s[len(remaining):]
            if all(c.isalpha() or c == "'" for c in tail):
                ids.append(i)
        for L in range(1, len(remaining)):  # token that is a proper prefix of what is still required
            ids += self.by_str.get(remaining[:L], [])
        out = self.torch.tensor(ids, device="cuda") if ids else None
        self._cache[remaining] = out
        return out

    def predict(self, ctx, prefix, topn=5):
        torch = self.torch
        ids = self.tok(ctx, add_special_tokens=False)["input_ids"][-CTX_TOKENS:]
        if self.bos is not None:
            ids = [self.bos] + ids
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(torch.tensor([ids], device="cuda"), use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            hyps = [("", 0.0, " " + prefix)]  # generated text, logprob, part of the typed prefix still to match
            finished = {}
            for step in range(STEPS + 1):
                lp = torch.log_softmax(logits.float(), dim=-1)
                pbl = torch.logsumexp(lp.masked_fill(~self.bmask, -1e9), dim=-1).tolist()
                for r, (text, score, rem) in enumerate(hyps):
                    if not rem and text.strip():
                        w = text.strip().lower()
                        s = score + pbl[r]
                        finished[w] = s if w not in finished else math.log(math.exp(finished[w]) + math.exp(s))
                if step == STEPS:
                    break
                cand = []  # (score, parent row, token id, text, still-required prefix)
                free = [r for r, h in enumerate(hyps) if not h[2]]
                if free:
                    sub = lp[free][:, self.cont]
                    tv, ti = torch.topk(sub, min(BEAM, sub.shape[1]), dim=1)
                    tv, ti = tv.tolist(), ti.tolist()
                    for row, r in enumerate(free):
                        text, score, _ = hyps[r]
                        for v, j in zip(tv[row], ti[row]):
                            tid = self.cont_list[j]
                            cand.append((score + v, r, tid, text + self.strs[tid], ""))
                for r, (text, score, rem) in enumerate(hyps):
                    if not rem:
                        continue
                    allow = self.allowed(rem)
                    if allow is None or len(allow) == 0:
                        continue
                    top = torch.topk(lp[r, allow], min(BEAM, len(allow)))
                    for v, j in zip(top.values.tolist(), top.indices.tolist()):
                        tid = int(allow[j])
                        s = self.strs[tid]
                        cand.append((score + v, r, tid, text + s, "" if s.startswith(rem) else rem[len(s):]))
                if not cand:
                    break
                cand.sort(key=lambda c: -c[0])
                cand = cand[:BEAM]
                past.reorder_cache(torch.tensor([c[1] for c in cand], device="cuda"))  # also fans the cache out to the beam
                out = self.model(torch.tensor([[c[2]] for c in cand], device="cuda"), past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[:, -1, :]
                hyps = [(c[3], c[0], c[4]) for c in cand]
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        pl = prefix.lower()
        finished = {w: v for w, v in finished.items() if w.startswith(pl) and w != pl}  # never suggest what is already typed
        total = sum(math.exp(v) for v in finished.values()) or 1e-30
        ranked = sorted(finished.items(), key=lambda kv: -kv[1])[:topn]
        return [(w, math.exp(v) / total, math.exp(v)) for w, v in ranked], ms


from bisect import bisect_left


def run_model(name, per_set=None, limit=None):
    os.makedirs(OUT, exist_ok=True)
    targets = make_targets()
    if per_set:
        counts, sel = {}, []
        for t in targets:
            counts[t["set"]] = counts.get(t["set"], 0) + 1
            if counts[t["set"]] <= per_set:
                sel.append(t)
        targets = sel
    if limit:
        targets = targets[:limit]
    lab = Lab(name)
    path = f"{OUT}/{name.replace('/', '__')}.jsonl"
    # warm-up
    lab.predict("This is a short warm up sentence about the", "wea")
    with open(path, "w") as f:
        meta = {"model": name, "params": lab.params, "type": "meta"}
        f.write(json.dumps(meta) + "\n")
        for t in targets:
            w = t["word"]
            for k in range(0, min(KMAX, len(w) - 1) + 1):
                preds, ms = lab.predict(t["ctx"], w[:k])
                f.write(json.dumps({"type": "q", "model": name, "set": t["set"], "word": w, "k": k, "ms": round(ms, 1),
                                    "preds": [(p, round(c, 4), round(r, 5)) for p, c, r in preds]}) + "\n")
    import torch, gc
    del lab
    gc.collect()
    torch.cuda.empty_cache()
    return path


def run_freq(per_set=None):
    """Baseline like the engine without n-grams: most common English words that start with what you typed."""
    from wordfreq import top_n_list, zipf_frequency
    os.makedirs(OUT, exist_ok=True)
    words = [w for w in top_n_list("en", 100000) if w.isalpha()]
    freq = {w: 10 ** zipf_frequency(w, "en") for w in words}
    words.sort()
    targets = make_targets()
    path = f"{OUT}/freq.jsonl"
    with open(path, "w") as f:
        f.write(json.dumps({"model": "freq", "params": 0, "type": "meta"}) + "\n")
        for t in targets:
            w = t["word"]
            for k in range(0, min(KMAX, len(w) - 1) + 1):
                pre = w[:k].lower()
                lo = bisect_left(words, pre)
                hi = bisect_left(words, pre + "\U0010ffff", lo)
                cand = sorted(words[lo:hi], key=lambda x: -freq[x])
                cand = [c for c in cand if c != pre][:5]
                tot = sum(freq[c] for c in words[lo:hi]) or 1
                f.write(json.dumps({"type": "q", "model": "freq", "set": t["set"], "word": w, "k": k, "ms": 0.0,
                                    "preds": [(c, round(freq[c] / tot, 4), 0) for c in cand]}) + "\n")
    return path
