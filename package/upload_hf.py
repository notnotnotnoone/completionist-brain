"""Upload all 4 fine-tuned completionist-brain models (merged HF weights + Q4_K_M GGUF) to Hugging Face.

Prerequisites (run once in your terminal; never paste tokens into chat):
    hf auth login

Usage:
    python package/upload_hf.py                 # uploads 4 repos: <user>/completionist-brain-<slug>
    python package/upload_hf.py --private       # create private repos
    python package/upload_hf.py --gguf-only     # upload only the quantized Q4_K_M GGUFs + manifest.json
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import LocalTokenNotFoundError

MODELS = [
    {
        "slug": "smollm2-360m",
        "base": "HuggingFaceTB/SmolLM2-360M",
        "params": "362M",
        "tau": 0.48,
        "top1_k2": "68.4%",
        "top3_k2": "84.0%",
        "gate65": "184.5 saved / 23.3 wrong (65% prec)",
    },
    {
        "slug": "qwen2.5-0.5b",
        "base": "Qwen/Qwen2.5-0.5B",
        "params": "494M",
        "tau": 0.51,
        "top1_k2": "68.1%",
        "top3_k2": "86.0%",
        "gate65": "176.5 saved / 22.5 wrong (65% prec)",
    },
    {
        "slug": "qwen3-0.6b-base",
        "base": "Qwen/Qwen3-0.6B-Base",
        "params": "596M",
        "tau": 0.51,
        "top1_k2": "67.1%",
        "top3_k2": "84.0%",
        "gate65": "175.2 saved / 21.8 wrong (66% prec)",
    },
    {
        "slug": "lfm2.5-230m",
        "base": "LiquidAI/LFM2.5-230M-Base",
        "params": "230M",
        "tau": 0.56,
        "top1_k2": "58.6%",
        "top3_k2": "79.1%",
        "gate65": "147.5 saved / 19.7 wrong (66% prec)",
    },
]


def _model_card(m: dict, repo_id: str, has_gguf: bool) -> str:
    gguf_note = f"\n- **Quantized GGUF (`Q4_K_M`)**: `{m['slug']}.gguf` included for fast local CPU inference via `llama.cpp`.\n" if has_gguf else ""
    return f"""---
base_model: {m['base']}
tags:
  - completionist
  - autocomplete
  - text-generation
  - gguf
  - lora-merged
library_name: transformers
---

# {repo_id}

Fine-tuned local autocomplete model for **Completionist** (system-wide English word + short-phrase autocomplete).

## Summary

- **Base model:** `{m['base']}` ({m['params']} parameters)
- **Training:** LoRA (`r=32, alpha=64, target_modules="all-linear"`), 2.0M tokens on a cleaned 5-bucket human-text mixture (WildChat user turns, SAMSum/DailyDialog casual, OASST2 prompter turns, AESLC emails, StackOverflow prose), merged into base weights.
- **Calibrated confidence gate (`tau`):** `{m['tau']}`
- **600-target benchmark:** Top-1@k2 `{m['top1_k2']}`, Top-3@k2 `{m['top3_k2']}`, Gate65 `{m['gate65']}`.{gguf_note}
"""


def default_gguf_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return base / "Completionist" / "models"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload the 4 fine-tuned Completionist models to Hugging Face.")
    parser.add_argument("--namespace", default="", help="HF username or org (defaults to logged-in user).")
    parser.add_argument("--prefix", default="completionist-brain-", help="Repo name prefix (default: completionist-brain-).")
    parser.add_argument("--private", action="store_true", help="Create private HF repositories.")
    parser.add_argument("--gguf-only", action="store_true", help="Upload only the Q4_K_M .gguf file + README.")
    parser.add_argument(
        "--hf-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "finetuned" / "models",
        help="Folder containing merged HuggingFace checkpoints.",
    )
    parser.add_argument("--gguf-dir", type=Path, default=default_gguf_dir(), help="Folder containing quantized .gguf files.")
    args = parser.parse_args(argv)

    api = HfApi()
    try:
        me = api.whoami()
    except LocalTokenNotFoundError:
        print(
            "Not logged in to Hugging Face. Run `hf auth login` in your terminal first, then re-run this script.",
            file=sys.stderr,
        )
        return 1

    namespace = args.namespace or me["name"]
    print(f"Authenticated as: {me['name']} -> uploading under namespace '{namespace}'")

    uploaded: list[str] = []
    for m in MODELS:
        slug = m["slug"]
        repo_id = f"{namespace}/{args.prefix}{slug}"
        hf_model_dir = args.hf_dir / slug
        gguf_file = args.gguf_dir / f"{slug}.gguf"

        if not args.gguf_only and not hf_model_dir.is_dir():
            print(f"[skip] Missing HF checkpoint dir: {hf_model_dir}", file=sys.stderr)
            continue

        print(f"\n=== Uploading {repo_id} ===")
        api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)

        if not args.gguf_only:
            print(f"  Uploading merged HF folder {hf_model_dir} ...")
            api.upload_folder(
                folder_path=str(hf_model_dir),
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload fine-tuned {slug} merged weights",
            )

        has_gguf = gguf_file.is_file()
        if has_gguf:
            print(f"  Uploading quantized GGUF {gguf_file.name} ({gguf_file.stat().st_size / 1e6:.1f} MB) ...")
            api.upload_file(
                path_or_fileobj=str(gguf_file),
                path_in_repo=gguf_file.name,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload Q4_K_M GGUF ({gguf_file.name})",
            )

        card = _model_card(m, repo_id, has_gguf=has_gguf)
        api.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add model card",
        )
        url = f"https://huggingface.co/{repo_id}"
        uploaded.append(url)
        print(f"  Done: {url}")

    print("\nUploaded models:")
    for url in uploaded:
        print(f"  - {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
