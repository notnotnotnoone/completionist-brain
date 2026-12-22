"""Stage 0 statistical baselines on the same 600 targets and same rules.

Models written (same jsonl schema as fastlab -> analyze.py reads them):
  freq   - wordfreq frequency list, bucket-normalised (same as old lab.run_freq)
  ngram  - interpolated absolute-discounting trigram over WikiText-103 train
           (public text; no eval targets seen), bucket/full-prob normalised
  ngram_cache - ngram + in-context word cache boost (words already in the context
           get a small absolute boost, simulating the app's rolling document cache)

The ngram model is word-level and scores whole candidate words conditioned on the
last two words of context; prefix typed letters only filter candidates.
"""
import json
import math
import os
import re
import sys
import time
from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict

CTX_TOKENS = 64
KMAX = 4
TOPN = 5
D = 0.75
WORD_RE = re.compile(r"[a-z']+")
MAX_CORPUS_TOKENS = int(os.environ.get("NGRAM_TOKENS", "6000000"))


def norm_words(text):
    return WORD_RE.findall(text.lower())


def print_model(name, rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name.replace("/", "__") + ".jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"model": name, "params": 0, "type": "meta"}) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def run_freq(targets, out_dir):
    try:
        from wordfreq import top_n_list, zipf_frequency
    except Exception as e:
        print("wordfreq unavailable:", e)
        return None
    words = [w for w in top_n_list("en", 100000) if w.isalpha()]
    freq = {w: 10 ** zipf_frequency(w, "en") for w in words}
    words.sort()
    import heapq
    total_all = sum(freq.values()) or 1.0
    top5_overall = [(w, round(freq[w] / total_all, 4), 0) for w in heapq.nlargest(5, words, key=freq.get)]
    # cache bucket top5 + total per prefix (k=1..4)
    bucket_cache = {}
    rows = []
    for t in targets:
        w = t["word"]
        for k in range(0, min(KMAX, len(w) - 1) + 1):
            pre = w[:k].lower()
            if k == 0:
                preds = top5_overall
            else:
                if pre in bucket_cache:
                    preds = bucket_cache[pre]
                else:
                    lo = bisect_left(words, pre)
                    hi = bisect_left(words, pre + "\U0010ffff", lo)
                    bucket = words[lo:hi]
                    tot = sum(freq[c] for c in bucket) or 1.0
                    top = heapq.nlargest(5, (c for c in bucket if c != pre), key=freq.get)
                    preds = [(c, round(freq[c] / tot, 4), 0) for c in top]
                    bucket_cache[pre] = preds
            rows.append({"type": "q", "model": "freq", "set": t["set"], "word": w, "k": k,
                         "ms": 0.0, "preds": preds})
    return print_model("freq", rows, out_dir)


def load_corpus_tokens(max_tokens=MAX_CORPUS_TOKENS):
    from datasets import load_dataset
    t0 = time.perf_counter()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    toks = []
    n = 0
    for r in ds:
        line = r["text"].strip()
        if not line or line.startswith("="):
            continue
        ws = norm_words(line)
        if ws:
            toks.extend(ws)
            n += len(ws)
        if n >= max_tokens:
            break
    # cut to exact max_tokens
    if len(toks) > max_tokens:
        toks = toks[:max_tokens]
    print(f"corpus tokens {len(toks)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return toks


def build_ngram(max_tokens=MAX_CORPUS_TOKENS):
    toks = load_corpus_tokens(max_tokens)
    # vocabulary: all words seen >=2 times, capped at 60000, plus unk at id 0
    from collections import Counter
    c1 = Counter(toks)
    vocab_words = [w for w, c in c1.most_common(60000) if c >= 2]
    stoi = {"<unk>": 0}
    for w in vocab_words:
        if w not in stoi:
            stoi[w] = len(stoi)
    V = len(stoi)
    words = [""] * V
    for w, i in stoi.items():
        words[i] = w
    ids = array("H" if V < 65536 else "I", (stoi.get(w, 0) for w in toks))
    del toks, c1
    N = len(ids)
    c1 = [0] * V
    c2 = {}
    c3 = {}
    tot2 = defaultdict(int)
    uniq2 = defaultdict(int)
    tot3 = defaultdict(int)
    uniq3 = defaultdict(int)
    for i in range(N):
        w = ids[i]
        c1[w] += 1
        if i >= 1:
            h = ids[i - 1]
            key = h * V + w
            v = c2.get(key)
            if v is None:
                c2[key] = 1
                uniq2[h] += 1
            else:
                c2[key] = v + 1
            tot2[h] += 1
            if i >= 2:
                h2 = ids[i - 2]
                key3 = (h2 * V + h) * V + w
                v3 = c3.get(key3)
                if v3 is None:
                    c3[key3] = 1
                    hh = h2 * V + h
                    uniq3[hh] += 1
                    tot3[hh] += 1
                else:
                    c3[key3] = v3 + 1
                    tot3[h2 * V + h] += 1
    print(f"ngram: V={V} N={N} bigrams={len(c2)} trigrams={len(c3)}", flush=True)
    return {"words": words, "stoi": stoi, "V": V, "N": N, "c1": c1, "c2": c2, "c3": c3,
            "tot2": tot2, "uniq2": uniq2, "tot3": tot3, "uniq3": uniq3}


def make_scorer(ng, cache_boost=0.0):
    words, stoi, V, N = ng["words"], ng["stoi"], ng["V"], ng["N"]
    c1, c2, c3 = ng["c1"], ng["c2"], ng["c3"]
    tot2, uniq2, tot3, uniq3 = ng["tot2"], ng["uniq2"], ng["tot3"], ng["uniq3"]
    unk = stoi["<unk>"]
    denom1 = N + 0.5 * V
    vocab_lower = [w for w in words]  # already lower
    # sorted list of (word, id) excluding unk
    sorted_vocab = sorted((w, i) for i, w in enumerate(words) if i != 0 and w)
    keys_sorted = [w for w, _ in sorted_vocab]

    def p1(w):
        return (c1[w] + 0.5) / denom1

    def p2(w, h):
        t = tot2.get(h, 0)
        if not t:
            return p1(w)
        c = c2.get(h * V + w, 0)
        return max(c - D, 0.0) / t + (D * uniq2.get(h, 0) / t) * p1(w)

    def p3(w, h2, h1):
        key = h2 * V + h1
        t = tot3.get(key, 0)
        if not t:
            return p2(w, h1)
        c = c3.get(key * V + w, 0)
        return max(c - D, 0.0) / t + (D * uniq3.get(key, 0) / t) * p2(w, h1)

    # precompute top unigram words for k=0 candidate shortlist
    top_uni = sorted(range(V), key=lambda i: -c1[i])[:3000]

    def context_history(ctx):
        ws = norm_words(ctx)[-2:]
        hs = [stoi.get(w, unk) for w in ws]
        while len(hs) < 2:
            hs.insert(0, unk)
        return hs[0], hs[1]

    def score_candidates(h2, h1, prefix, target_word, cache_words):
        pl = prefix.lower()
        if pl:
            lo = bisect_left(keys_sorted, pl)
            hi = bisect_left(keys_sorted, pl + "\U0010ffff", lo)
            cands = [(w, i) for w, i in sorted_vocab[lo:hi] if w != pl]
            # include target if absent and in vocab
            tw = target_word.lower()
            if tw not in [w for w, _ in cands] and tw in stoi and tw != pl and tw.startswith(pl):
                cands.append((tw, stoi[tw]))
            if not cands:
                return []
            # score all bucket words (needed for total probability over prefix)
            total = 0.0
            scored = []
            for w, i in cands:
                p = p3(i, h2, h1)
                if cache_words and i in cache_words:
                    p = p * (1.0 + cache_boost)
                total += p
                scored.append((w, p))
            scanned = [(w, p) for w, p in scored if total > 0]
            if not scanned:
                return []
            scored.sort(key=lambda x: -x[1])
            top = scored[:TOPN]
            tot = total or 1e-30
            return [(w, round(p / tot, 4), round(p / tot, 5)) for w, p in top]
        else:
            return None

    # Build continuation lists per history lazily via adjacency index (once per ngram model)
    cached_adj = ng.get("_adj")
    if cached_adj is None:
        adj2 = defaultdict(list)
        for key in c2:
            h, w = divmod(key, V)
            adj2[h].append(w)
        adj3 = defaultdict(list)
        for key in c3:
            hh, w = divmod(key, V)
            adj3[hh].append(w)
        cached_adj = (adj2, adj3)
        ng["_adj"] = cached_adj
    adj2, adj3 = cached_adj

    def score_k0(h2, h1, target_word, cache_words):
        ids_ = set(top_uni[:200])
        ids_.update(adj3.get(h2 * V + h1, ()))
        ids_.update(adj2.get(h1, ()))
        tw = target_word.lower()
        if tw in stoi:
            ids_.add(stoi[tw])
        # also guarantee unk-ish top via c1; already top_uni
        cands = []
        for i in ids_:
            w = words[i]
            if not w:
                continue
            p = p3(i, h2, h1)
            if cache_words and i in cache_words:
                p = p * (1.0 + cache_boost)
            cands.append((w, p))
        if not cands:
            return []
        cands.sort(key=lambda x: -x[1])
        top = cands[:TOPN]
        # normalise over full distribution: total prob = 1.0 (conditional on history, incl unk)
        total = 1.0
        return [(w, round(p / total, 4), round(p / total, 5)) for w, p in top]

    return score_candidates, score_k0, context_history


def run_ngram(targets, out_dir, ng, name, cache_boost=0.0):
    score_bucket, score_k0, history = make_scorer(ng, cache_boost=cache_boost)
    rows = []
    for t in targets:
        w = t["word"]
        h2, h1 = history(t["ctx"])
        cache_words = set()
        if cache_boost:
            for cw in norm_words(t["ctx"])[-200:]:
                cache_words.add(ng["stoi"].get(cw, 0))
            cache_words.discard(0)
        for k in range(0, min(KMAX, len(w) - 1) + 1):
            if k == 0:
                preds = score_k0(h2, h1, w, cache_words)
            else:
                preds = score_bucket(h2, h1, w[:k], w, cache_words)
            rows.append({"type": "q", "model": name, "set": t["set"], "word": w, "k": k,
                         "ms": 0.0, "preds": preds})
    return print_model(name, rows, out_dir)


def main():
    targets = json.load(open("/content/targets.json", encoding="utf-8"))
    out_dir = "/content/out_fast"
    t0 = time.perf_counter()
    fpath = run_freq(targets, out_dir)
    print("freq:", fpath, "in", round(time.perf_counter() - t0, 1), flush=True)
    t1 = time.perf_counter()
    ng = build_ngram()
    print("ngram built in", round(time.perf_counter() - t1, 1), flush=True)
    p = run_ngram(targets, out_dir, ng, "ngram", cache_boost=0.0)
    print("ngram:", p, "in", round(time.perf_counter() - t1, 1), flush=True)
    t2 = time.perf_counter()
    p = run_ngram(targets, out_dir, ng, "ngram_cache", cache_boost=2.0)
    print("ngram_cache:", p, "in", round(time.perf_counter() - t2, 1), flush=True)
    print("stage0_total_s", round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
