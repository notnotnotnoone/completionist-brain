"""Package the 4 fine-tuned completionist-brain checkpoints into quantized GGUFs.

Downloads the matching llama.cpp Windows CPU runtime (llama-server.exe, llama-quantize.exe)
and converter scripts into %LOCALAPPDATA%\\Completionist\\runtime\\llama\\, converts each
fine-tuned model in results/finetuned/models/ to Q4_K_M GGUF, saves them to
%LOCALAPPDATA%\\Completionist\\models\\, and writes manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

LLAMA_TAG = "b13595"
LLAMA_BIN_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"llama-{LLAMA_TAG}-bin-win-cpu-x64.zip"
)
LLAMA_SRC_URL = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_TAG}.zip"

MODELS = [
    {
        "slug": "smollm2-360m",
        "name": "SmolLM2-360M (FT)",
        "base": "HuggingFaceTB/SmolLM2-360M",
        "params_m": 362,
        "tau": 0.48,
        "bench_top1_k2": 68.4,
        "bench_top3_k2": 84.0,
        "bench_gate65_saved": 184.5,
    },
    {
        "slug": "qwen2.5-0.5b",
        "name": "Qwen2.5-0.5B (FT)",
        "base": "Qwen/Qwen2.5-0.5B",
        "params_m": 494,
        "tau": 0.51,
        "bench_top1_k2": 68.1,
        "bench_top3_k2": 86.0,
        "bench_gate65_saved": 176.5,
    },
    {
        "slug": "qwen3-0.6b-base",
        "name": "Qwen3-0.6B-Base (FT)",
        "base": "Qwen/Qwen3-0.6B-Base",
        "params_m": 596,
        "tau": 0.51,
        "bench_top1_k2": 67.1,
        "bench_top3_k2": 84.0,
        "bench_gate65_saved": 175.2,
    },
    {
        "slug": "lfm2.5-230m",
        "name": "LFM2.5-230M (FT)",
        "base": "LiquidAI/LFM2.5-230M-Base",
        "params_m": 230,
        "tau": 0.56,
        "bench_top1_k2": 58.6,
        "bench_top3_k2": 79.1,
        "bench_gate65_saved": 147.5,
    },
]


def default_completionist_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return base / "Completionist"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"Downloading {url} -> {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "completionist-brain"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def ensure_llama_runtime(runtime_dir: Path) -> tuple[Path, Path, Path]:
    """Ensure llama-server.exe, llama-quantize.exe, and convert_hf_to_gguf.py exist."""
    bin_dir = runtime_dir / "bin"
    src_dir = runtime_dir / "src"
    quantize = bin_dir / "llama-quantize.exe"
    server = bin_dir / "llama-server.exe"
    converter = src_dir / "convert_hf_to_gguf.py"

    if not (quantize.exists() and server.exists()):
        zip_path = runtime_dir / f"llama-{LLAMA_TAG}-bin-win-cpu-x64.zip"
        _download(LLAMA_BIN_URL, zip_path)
        bin_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {zip_path.name} -> {bin_dir} ...")
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = Path(member.filename).name
                with zf.open(member) as src, open(bin_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)

    if not (converter.exists() and (src_dir / "conversion").exists()):
        zip_path = runtime_dir / f"llama-{LLAMA_TAG}-src.zip"
        _download(LLAMA_SRC_URL, zip_path)
        src_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting converter + conversion + gguf-py from {zip_path.name} ...")
        prefix = f"llama.cpp-{LLAMA_TAG}/"
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                rel = member.filename
                if not rel.startswith(prefix):
                    continue
                sub = rel[len(prefix):]
                if (
                    sub == "convert_hf_to_gguf.py"
                    or sub.startswith("gguf-py/")
                    or sub.startswith("conversion/")
                ):
                    out = src_dir / sub
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)

    return server, quantize, converter


def convert_model(
    model_info: dict,
    src_root: Path,
    models_dir: Path,
    quantize_exe: Path,
    converter_py: Path,
    quant: str = "Q4_K_M",
    force: bool = False,
) -> dict:
    slug = model_info["slug"]
    hf_dir = src_root / slug
    if not hf_dir.exists():
        raise FileNotFoundError(f"Missing fine-tuned checkpoint: {hf_dir}")

    models_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = models_dir / f"{slug}.gguf"
    tmp_f16 = models_dir / f"{slug}.f16.tmp.gguf"

    if out_gguf.exists() and out_gguf.stat().st_size > 1_000_000 and not force:
        print(f"[skip] {slug}: {out_gguf} already exists ({out_gguf.stat().st_size / 1e6:.1f} MB)")
    else:
        env = os.environ.copy()
        gguf_py = str(converter_py.parent / "gguf-py")
        env["PYTHONPATH"] = gguf_py + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        print(f"[1/2] Converting {slug} -> f16 GGUF ...")
        subprocess.run(
            [
                sys.executable,
                str(converter_py),
                str(hf_dir),
                "--outfile",
                str(tmp_f16),
                "--outtype",
                "f16",
            ],
            check=True,
            env=env,
        )

        print(f"[2/2] Quantizing {slug} -> {quant} ...")
        subprocess.run(
            [str(quantize_exe), str(tmp_f16), str(out_gguf), quant],
            check=True,
        )
        tmp_f16.unlink(missing_ok=True)
        print(f"[ok]   {slug}: {out_gguf.stat().st_size / 1e6:.1f} MB")

    return {
        **model_info,
        "quant": quant,
        "file": out_gguf.name,
        "path": str(out_gguf),
        "size_bytes": out_gguf.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert fine-tuned completionist-brain models to quantized GGUF.")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "finetuned" / "models",
        help="Folder containing fine-tuned HuggingFace checkpoints.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_completionist_dir() / "models",
        help="Destination folder for quantized .gguf files and manifest.json.",
    )
    parser.add_argument(
        "--runtime",
        type=Path,
        default=default_completionist_dir() / "runtime" / "llama",
        help="Destination folder for llama.cpp runtime binaries.",
    )
    parser.add_argument("--quant", default="Q4_K_M", help="Quantization type (default: Q4_K_M).")
    parser.add_argument("--force", action="store_true", help="Re-convert even if .gguf already exists.")
    args = parser.parse_args(argv)

    server_exe, quantize_exe, converter_py = ensure_llama_runtime(args.runtime)
    entries = [
        convert_model(m, args.src, args.out, quantize_exe, converter_py, quant=args.quant, force=args.force)
        for m in MODELS
    ]

    manifest = {
        "schema": 1,
        "llama_tag": LLAMA_TAG,
        "llama_server": str(server_exe),
        "models_dir": str(args.out),
        "models": entries,
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote manifest: {manifest_path}")
    for e in entries:
        print(f"  - {e['slug']:18s} {e['size_bytes'] / 1e6:6.1f} MB  tau={e['tau']}  ({e['quant']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
