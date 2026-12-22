"""Upload all 4 fine-tuned completionist-brain models into a SINGLE Hugging Face repo.

Layout in `notnotnotnoone/completionist-brain`:
  README.md
  gguf/
    manifest.json
    smollm2-360m.gguf
    qwen2.5-0.5b.gguf
    qwen3-0.6b-base.gguf
    lfm2.5-230m.gguf
  hf/
    smollm2-360m/...
    qwen2.5-0.5b/...
    qwen3-0.6b-base/...
    lfm2.5-230m/...
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import LocalTokenNotFoundError

MODELS = [
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M", "362M", "0.48", "68.4%", "84.0%", "184.5 / 23.3", "270.6 MB"),
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B", "494M", "0.51", "68.1%", "86.0%", "176.5 / 22.5", "397.8 MB"),
    ("qwen3-0.6b-base", "Qwen/Qwen3-0.6B-Base", "596M", "0.51", "67.1%", "84.0%", "175.2 / 21.8", "396.7 MB"),
    ("lfm2.5-230m", "LiquidAI/LFM2.5-230M-Base", "230M", "0.56", "58.6%", "79.1%", "147.5 / 19.7", "153.4 MB"),
]


def _readme(repo_id: str) -> str:
    rows = "\n".join(
        f"| `gguf/{slug}.gguf` | `hf/{slug}/` | `{base}` | {params} | `{tau}` | {t1} | {t3} | {g65} | {size} |"
        for slug, base, params, tau, t1, t3, g65, size in MODELS
    )
    return f"""---
license: mit
language:
  - en
tags:
  - completionist
  - autocomplete
  - text-generation
  - gguf
  - lora
---

# completionist-brain

Fine-tuned local autocomplete models (both quantized `Q4_K_M` GGUFs and merged HuggingFace checkpoints) for **[Completionist](https://github.com/notnotnotnoone/completionist)**, a system-wide Windows autocomplete engine.

- Code, benchmarks, and packaging: [github.com/notnotnotnoone/completionist-brain](https://github.com/notnotnotnoone/completionist-brain)
- Main app & `/test` model arena: [github.com/notnotnotnoone/completionist](https://github.com/notnotnotnoone/completionist)
- Training recipe & dataset details: [train/OVERVIEW.md](https://github.com/notnotnotnoone/completionist-brain/blob/main/train/OVERVIEW.md)

## Files

| GGUF (`Q4_K_M`) | Merged HF weights | Base | Params | `tau` | top1@k2 | top3@k2 | gate65 saved/wrong | GGUF size |
|---|---|---|---:|---:|---|---|---|---|
{rows}

`gguf/manifest.json` stores the metadata and calibrated `tau` thresholds read directly by Completionist's local engine and `/test` arena.

## Usage with Completionist

Download the `gguf/` files into `%LOCALAPPDATA%\\Completionist\\models\\` and launch the `/test` blind ranking arena:

```bash
uv run completionist-test serve --open
```

Or run directly with `llama.cpp`:

```bash
llama-server -m gguf/lfm2.5-230m.gguf --port 8080
```

## Training summary

All four models were fine-tuned with LoRA (`r=32`, `alpha=64`, `dropout=0.05`, `target_modules="all-linear"`) for 2.0M tokens (976 steps, batch `16x128`, AdamW LR `2e-4`, cosine schedule) on a cleaned 5-bucket human-text mixture (WildChat user turns, SAMSum + DailyDialog, OASST2 prompter turns, AESLC emails, StackOverflow prose) with an 8-word shingle leakage guard against all 600 benchmark target contexts. Adapters were merged into standalone checkpoints.

## Data and limitations

These checkpoints are a first 2M-token LoRA pass optimized for next-word prediction and short local continuations on laptop CPU. Better multi-word phrase quality and stopping calibration are tracked in Completionist's `2.4.0` roadmap. Weights only — raw training corpora are not redistributed.

## License and credits

MIT, matching `completionist-brain` and `completionist`. Built on `HuggingFaceTB/SmolLM2-360M`, `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen3-0.6B-Base`, `LiquidAI/LFM2.5-230M-Base`, and `llama.cpp`.
"""


def default_gguf_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return base / "Completionist" / "models"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload all 4 models into one HF repo.")
    parser.add_argument("--repo", default="notnotnotnoone/completionist-brain")
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--hf-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "finetuned" / "models",
    )
    parser.add_argument("--gguf-dir", type=Path, default=default_gguf_dir())
    args = parser.parse_args(argv)

    api = HfApi()
    try:
        me = api.whoami()
    except LocalTokenNotFoundError:
        print("Not logged in to Hugging Face. Run `hf auth login` first.", file=sys.stderr)
        return 1

    print(f"Authenticated as: {me['name']} -> uploading all 4 models to {args.repo}")
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)

    # 1. Unified README
    api.upload_file(
        path_or_fileobj=_readme(args.repo).encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="model",
        commit_message="Add unified completionist-brain model card",
    )

    # 2. GGUF folder (all 4 quantized models + manifest.json)
    for slug, *_ in MODELS:
        gguf_path = args.gguf_dir / f"{slug}.gguf"
        if gguf_path.is_file():
            print(f"  Uploading gguf/{slug}.gguf ({gguf_path.stat().st_size / 1e6:.1f} MB) ...")
            api.upload_file(
                path_or_fileobj=str(gguf_path),
                path_in_repo=f"gguf/{slug}.gguf",
                repo_id=args.repo,
                repo_type="model",
                commit_message=f"Upload gguf/{slug}.gguf",
            )
    manifest_path = args.gguf_dir / "manifest.json"
    if manifest_path.is_file():
        api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo="gguf/manifest.json",
            repo_id=args.repo,
            repo_type="model",
            commit_message="Upload gguf/manifest.json",
        )

    # 3. Merged HuggingFace checkpoints under hf/<slug>/
    for slug, *_ in MODELS:
        folder = args.hf_dir / slug
        if folder.is_dir():
            print(f"  Uploading hf/{slug}/ ...")
            api.upload_folder(
                folder_path=str(folder),
                path_in_repo=f"hf/{slug}",
                repo_id=args.repo,
                repo_type="model",
                commit_message=f"Upload merged HF checkpoint hf/{slug}",
            )

    print(f"\nDone: https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
