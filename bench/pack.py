import os, tarfile
srcs = ["/content/out_fast", "/content/targets.json", "/content/prefetch.json"]
out = "/content/brain_results.tgz"
with tarfile.open(out, "w:gz") as t:
    for s in srcs:
        if os.path.exists(s):
            t.add(s, arcname=os.path.basename(s))
print("packed", out, round(os.path.getsize(out)/1e6, 1), "MB")
