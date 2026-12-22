"""Clean the downloaded public datasets into per-bucket train/val JSONL.gz corpora.

Buckets:
  wildchat      allenai/WildChat-4.8M: role == user, English, assistant replies dropped
  casual        knkarthick/samsum + roskoN/dailydialog: messenger/spoken chat lines
  oasst         OpenAssistant/oasst2: English human prompter turns
  email         Yale-LILY/aeslc: Enron email bodies, signatures/forward chains stripped
  tech          pacovaldez/stackoverflow-questions: HTML/code stripped title+body

Also removes any document containing an 8-word shingle from the 600 benchmark target
contexts, so the held-out scoreboard cannot be leaked into training.
"""
import csv
import glob
import gzip
import html
import json
import os
import re
import time
import zipfile
from collections import defaultdict

import pyarrow.parquet as pq

RAW = "/content/data_raw"
OUT = "/content/data_processed/clean"
os.makedirs(OUT, exist_ok=True)

# ---------------- leakage guard ----------------
TARGETS = json.load(open("/content/targets.json", encoding="utf-8"))
_word_re = re.compile(r"[a-z0-9']+")
_bench_index = defaultdict(set)
for _t in TARGETS:
    _ws = _word_re.findall(_t["ctx"].lower())[-90:]
    for _i in range(max(0, len(_ws) - 7)):
        _sh = " ".join(_ws[_i:_i + 8])
        _bench_index[_ws[_i]].add(_sh)


def leaks_benchmark(text):
    ws = _word_re.findall(text.lower())
    if len(ws) < 8:
        return False
    for i in range(len(ws) - 7):
        s = _bench_index.get(ws[i])
        if s is not None and " ".join(ws[i:i + 8]) in s:
            return True
    return False


def clean_ws(s):
    if not isinstance(s, str):
        return ""
    s = s.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def norm_email(body):
    if not isinstance(body, str):
        return ""
    s = body.replace("\r\n", "\n").replace("\r", "\n")
    # strip forwarded / original-message chains
    cut_patterns = [
        r"(?im)^\s*-{2,}\s*(Original Message|Forwarded by|Forwarded message|Original)\s*-{2,}\s*$",
        r"(?im)^\s*(Original Message|Forwarded message)\s*:?\s*$",
        r"(?im)^\s*On .{0,160}wrote:\s*$",
        r"(?im)^\s*_{5,}\s*$",
        r"(?im)^\s*(From|Sent|To|Cc|Bcc|Subject|Date):\s+.+$",
    ]
    for pat in cut_patterns:
        m = re.search(pat, s)
        if m:
            # only cut if the hit is not at the very start with real body before it
            if m.start() > 0:
                s = s[:m.start()]
    lines = []
    for ln in s.split("\n"):
        if ln.lstrip().startswith(">"):
            continue
        lines.append(ln)
    # strip signature: sign-off near the end
    sign_re = re.compile(r"(?i)^\s*(best|kind|warm|warmest)?\s*(regards|wishes|thanks|thank you|sincerely|cheers|best|respectfully),?\s*$")
    nonempty = [i for i, l in enumerate(lines) if l.strip()]
    tail = nonempty[-8:]
    for i in tail:
        if sign_re.match(lines[i]):
            lines = lines[:i]
            break
    # drop trailing contact/title/disclaimer junk lines
    cleaned = []
    for ln in lines:
        t = ln.strip()
        if not t:
            cleaned.append("")
            continue
        low = t.lower()
        if len(t) > 220 and ("confidential" in low or "privileged" in low or "intended recipient" in low):
            continue
        if re.match(r"^(\+?\d[\d\-\.\s\(\)]{6,}|https?://\S+|www\.\S+|\S+@\S+\.\S+)$", t):
            continue
        cleaned.append(t)
    return clean_ws("\n".join(cleaned))


def norm_html_so(title, body):
    body = body or ""
    # remove code blocks and code tags before stripping tags
    body = re.sub(r"(?is)<(pre|code|script|style)\b[^>]*>.*?</\1>", " ", body)
    body = re.sub(r"(?s)```.*?```", " ", body)
    body = re.sub(r"(?s)<[^>]+>", " ", body)
    body = html.unescape(body)
    body = re.sub(r"https?://\S+", " ", body)
    body = re.sub(r"[ \t]+", " ", body)
    title = html.unescape(title or "")
    title = re.sub(r"<[^>]+>", " ", title)
    return clean_ws((title + "\n" + body).strip())


class Sink:
    def __init__(self, name, paths=None):
        self.name = name
        if paths is not None:
            tr_path, va_path = paths
        else:
            tr_path = os.path.join(OUT, f"{name}_train.jsonl.gz")
            va_path = os.path.join(OUT, f"{name}_val.jsonl.gz")
        self.tr_path, self.va_path = tr_path, va_path
        self.train = gzip.open(tr_path, "wt", encoding="utf-8", compresslevel=1)
        self.val = gzip.open(va_path, "wt", encoding="utf-8", compresslevel=1)
        self.stats = {"bucket": name, "docs_train": 0, "docs_val": 0, "chars_train": 0,
                      "chars_val": 0, "drop_short": 0, "drop_leak": 0, "seen": 0}

    def add(self, text, min_len=15):
        self.stats["seen"] += 1
        text = clean_ws(text)
        if len(text) < min_len:
            self.stats["drop_short"] += 1
            return
        if leaks_benchmark(text):
            self.stats["drop_leak"] += 1
            return
        rec = json.dumps({"text": text}, ensure_ascii=False)
        if self.stats["seen"] % 50 == 0:
            self.val.write(rec + "\n")
            self.stats["docs_val"] += 1
            self.stats["chars_val"] += len(text)
        else:
            self.train.write(rec + "\n")
            self.stats["docs_train"] += 1
            self.stats["chars_train"] += len(text)

    def close(self):
        self.train.close()
        self.val.close()
        out = dict(self.stats)
        out["_paths"] = [self.tr_path, self.va_path]
        return out


def _wildchat_chunk(args):
    part, files = args
    parts_dir = os.path.join(OUT, ".wildchat_parts")
    os.makedirs(parts_dir, exist_ok=True)
    tr = os.path.join(parts_dir, f"part{part:02d}_train.jsonl.gz")
    va = os.path.join(parts_dir, f"part{part:02d}_val.jsonl.gz")
    sink = Sink("wildchat", paths=(tr, va))
    cols = ["language", "conversation.list.element.role", "conversation.list.element.content"]
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4000, columns=cols):
            for row in batch.to_pylist():
                if row.get("language") != "English":
                    continue
                for msg in (row.get("conversation") or []):
                    if msg.get("role") == "user":
                        content = msg.get("content")
                        if isinstance(content, list):
                            content = " ".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content)
                        sink.add(content, min_len=15)
    return sink.close()


def process_wildchat():
    t0 = time.perf_counter()
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(glob.glob(os.path.join(RAW, "wildchat", "data", "*.parquet")))
    # The full 86-shard download (15.3 GB) is on disk; clean a representative capped sample
    # (first shards are shuffled by conversation) because training only needs a few million tokens.
    limit = int(os.environ.get("WILDCHAT_FILES_LIMIT", "12"))
    if limit > 0:
        files = files[:limit]
    parts_dir = os.path.join(OUT, ".wildchat_parts")
    if os.path.isdir(parts_dir):
        import shutil
        shutil.rmtree(parts_dir)
    n_workers = min(8, os.cpu_count() or 4)
    chunks = [(i, files[i::n_workers]) for i in range(n_workers)]
    print(f"  wildchat parallel: {len(files)} files / {n_workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_wildchat_chunk, chunks))
    # merge gzip members (valid to concatenate gzip streams)
    import shutil
    for kind, idx in (("train", 0), ("val", 1)):
        final = os.path.join(OUT, f"wildchat_{kind}.jsonl.gz")
        with open(final, "wb") as fout:
            for r in results:
                p = r["_paths"][idx]
                if os.path.exists(p):
                    with open(p, "rb") as fin:
                        shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
                    os.remove(p)
    stats = {"bucket": "wildchat", "docs_train": 0, "docs_val": 0, "chars_train": 0,
             "chars_val": 0, "drop_short": 0, "drop_leak": 0, "seen": 0}
    for r in results:
        for k in stats:
            if k != "bucket":
                stats[k] += r.get(k, 0)
    try:
        os.rmdir(os.path.join(OUT, ".wildchat_parts"))
    except Exception:
        pass
    print(f"  wildchat merged: {stats['docs_train']} train docs, {stats['docs_val']} val, "
          f"leak={stats['drop_leak']} in {time.perf_counter()-t0:.1f}s", flush=True)
    return stats


def process_casual():
    sink = Sink("casual")
    # samsum
    base = os.path.join(RAW, "samsum")
    for split in ["train", "validation", "test"]:
        path = os.path.join(base, f"{split}.csv")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                dial = row.get("dialogue") or ""
                lines = []
                for ln in dial.splitlines():
                    ln = re.sub(r"^[^:\n]{1,32}:\s*", "", ln.strip())
                    if ln:
                        lines.append(ln)
                if lines:
                    sink.add("\n".join(lines), min_len=15)
    # dailydialog
    base = os.path.join(RAW, "dailydialog")
    for fn in sorted(os.listdir(base)):
        if not fn.endswith(".zip"):
            continue
        with zipfile.ZipFile(os.path.join(base, fn)) as z:
            for name in z.namelist():
                m = re.search(r"/(dialogues_(train|validation|test)\.txt)$", name)
                if not m:
                    continue
                data = z.read(name).decode("utf-8", errors="ignore")
                for line in data.splitlines():
                    utts = [re.sub(r"\s+", " ", u).strip() for u in line.split("__eou__")]
                    utts = [u for u in utts if u]
                    if utts:
                        sink.add(" ".join(utts), min_len=15)
    return sink.close()


def process_oasst2():
    sink = Sink("oasst")
    base = os.path.join(RAW, "oasst2", "data")
    for path in sorted(glob.glob(os.path.join(base, "*.parquet"))):
        if "validation" in path:
            continue
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=5000, columns=["text", "role", "lang", "deleted", "synthetic"]):
            for row in batch.to_pylist():
                if row.get("lang") != "en" or row.get("role") != "prompter":
                    continue
                if row.get("deleted") is True or row.get("synthetic") is True:
                    continue
                sink.add(row.get("text") or "", min_len=15)
    return sink.close()


def process_aeslc():
    sink = Sink("email")
    base = os.path.join(RAW, "aeslc", "data")
    for path in sorted(glob.glob(os.path.join(base, "*.parquet"))):
        if "test" in os.path.basename(path):
            continue
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2000, columns=["email_body"]):
            for row in batch.to_pylist():
                sink.add(norm_email(row.get("email_body") or ""), min_len=30)
    return sink.close()


def process_stackoverflow():
    sink = Sink("tech")
    base = os.path.join(RAW, "stackoverflow")
    files = sorted(glob.glob(os.path.join(base, "data", "post_questions_*", "*.parquet")))
    files = [f for f in files if "test" not in f]
    limit = int(os.environ.get("SO_FILES_LIMIT", "10"))
    if limit > 0:
        files = files[:limit]
    for fi, path in enumerate(files):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2000, columns=["title", "body"]):
            for row in batch.to_pylist():
                sink.add(norm_html_so(row.get("title") or "", row.get("body") or ""), min_len=60)
        if fi % 5 == 0 or fi == len(files) - 1:
            print(f"  stackoverflow {fi+1}/{len(files)} files train={sink.stats['docs_train']}", flush=True)
    return sink.close()


def main():
    stats = []
    for fn in [process_wildchat, process_casual, process_oasst2, process_aeslc, process_stackoverflow]:
        t0 = time.perf_counter()
        print("PROCESS", fn.__name__, flush=True)
        st = fn()
        st["seconds"] = round(time.perf_counter() - t0, 1)
        stats.append(st)
        print("STAT", json.dumps(st), flush=True)
        json.dump(stats, open("/content/data_processed/stats.json", "w"), indent=1)
    print("PREPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
