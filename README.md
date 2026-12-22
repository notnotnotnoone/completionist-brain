# completionist-brain

**[🤗 Model weights & GGUFs on Hugging Face: `notnotnotnoone/completionist-brain`](https://huggingface.co/notnotnotnoone/completionist-brain)** — `smollm2-360m`, `qwen2.5-0.5b`, `qwen3-0.6b-base`, and `lfm2.5-230m` (both merged HuggingFace weights and `Q4_K_M` GGUFs).

**Which small local model completes human English best?** This is the benchmark, fine-tuning, and GGUF packaging lab for **[Completionist](https://github.com/notnotnotnoone/completionist)**, a system-wide Windows autocomplete engine. Four finalist models were LoRA fine-tuned on the same cleaned human-text mixture, scored on a fixed 600-target benchmark, quantized to `Q4_K_M` GGUF for laptop CPU inference, and wired into Completionist's `/test` blind ranking arena.

![license](https://img.shields.io/badge/license-MIT-blue) ![python](https://img.shields.io/badge/python-3.11%2B-blue)

```bash
python package/convert_gguf.py
```

```text
Wrote manifest: %LOCALAPPDATA%\Completionist\models\manifest.json
  - smollm2-360m        270.6 MB  tau=0.48  (Q4_K_M)
  - qwen2.5-0.5b        397.8 MB  tau=0.51  (Q4_K_M)
  - qwen3-0.6b-base     396.7 MB  tau=0.51  (Q4_K_M)
  - lfm2.5-230m         153.4 MB  tau=0.56  (Q4_K_M)
```

## What I found

Small dense models fine-tuned on just 2.0M tokens of cleaned human prose beat every statistical baseline and gain measurable accuracy right away:

- **SmolLM2-360M (FT)** leads at the 65% confidence gate with **184.5 net keystrokes saved / 23.3 wrong** (+6.7 saved over its base model; top-1@k2 `67.4% -> 68.4%`).
- **Qwen2.5-0.5B (FT)** hits the highest top-3 accuracy after 2 letters (**86.0%** top-3@k2, **68.1%** top-1@k2), and **Qwen3-0.6B-Base (FT)** improves top-1@k2 from `65.8% -> 67.1%`.
- **LFM2.5-230M (FT)** is the smallest and fastest on laptop CPU (**153.4 MB** `Q4_K_M`, ~120 ms total in the `/test` arena vs ~198–269 ms for the dense models) and improved top-3@k2 from `75.6% -> 79.1%`.
- **`ibm-granite/granite-4.0-h-350m-base`** led the zero-shot shootout (`183.5 saved / 22.2 wrong` at gate65), but its Mamba/conv1d Triton backward pass hung under LoRA on a Colab T4. It remains an open candidate for a future L4/A100 run.

## How it works

1. **Fixed scoreboard (`bench/`):** 600 public-text target words across four registers (Wikipedia formal, Yelp casual, Enron email, OpenAssistant human), scored after 0–4 typed letters with constrained prefix beam search. Ranked by `probability * net_keystrokes_saved` (`len(word) - k - 1`) with a calibrated confidence gate (`tau`).
2. **LoRA fine-tuning (`train/`):** All four finalists trained on the same 2.0M-token mixture (976 steps, batch `16x128`, LoRA `r=32, alpha=64, dropout=0.05, all-linear`, AdamW LR `2e-4`, cosine schedule) and merged into standalone checkpoints.
3. **GGUF packaging (`package/convert_gguf.py`):** Converts each merged checkpoint to `Q4_K_M` GGUF via `llama.cpp` and writes `manifest.json` with calibrated `tau` values for Completionist's local engine and `/test` arena.

## Results

Exact same 600-target benchmark (base -> fine-tuned):

| Model | Params | top1@k2 | top3@k2 | gate65 saved/wrong | gate75 saved/wrong | Q4_K_M size | `tau` |
|---|---:|---|---|---|---|---:|---:|
| **SmolLM2-360M (FT)** | 362M | 67.4% -> **68.4%** | 84.7% -> 84.0% | 177.8/22.8 -> **184.5/23.3** | 168.8/13.3 -> 168.2/13.2 | 270.6 MB | `0.48` |
| **Qwen2.5-0.5B (FT)** | 494M | 66.8% -> **68.1%** | 85.0% -> **86.0%** | 177.5/22.7 -> 176.5/22.5 | 160.2/12.8 -> 158.7/12.7 | 397.8 MB | `0.51` |
| **Qwen3-0.6B-Base (FT)** | 596M | 65.8% -> **67.1%** | 84.0% -> 84.0% | 177.7/22.3 -> 175.2/21.8 | 163.8/13.2 -> 163.7/12.5 | 396.7 MB | `0.51` |
| **LFM2.5-230M (FT)** | 230M | 59.6% -> 58.6% | 75.6% -> **79.1%** | 151.2/20.0 -> 147.5/19.7 | 137.2/11.3 -> **139.8/11.8** | 153.4 MB | `0.56` |

Full Stage 0–1b shootout numbers live in [`results/report.md`](results/report.md) and [`train/OVERVIEW.md`](train/OVERVIEW.md).

## Models

All four models (both `Q4_K_M` GGUFs and merged HuggingFace checkpoints) live in one Hugging Face repository: **[`notnotnotnoone/completionist-brain`](https://huggingface.co/notnotnotnoone/completionist-brain)**.

| Model | Base | GGUF (`Q4_K_M`) | Merged HF checkpoint |
|---|---|---|---|
| SmolLM2-360M (FT) | `HuggingFaceTB/SmolLM2-360M` | [`gguf/smollm2-360m.gguf`](https://huggingface.co/notnotnotnoone/completionist-brain/tree/main/gguf) | [`hf/smollm2-360m/`](https://huggingface.co/notnotnotnoone/completionist-brain/tree/main/hf/smollm2-360m) |
| Qwen2.5-0.5B (FT) | `Qwen/Qwen2.5-0.5B` | [`gguf/qwen2.5-0.5b.gguf`](https://huggingface.co/notnotnotnoone/completionist-brain/tree/main/gguf) | [`hf/qwen2.5-0.5b/`](https://huggingface.co/notnotnotnoone/completionist-brain/tree/main/hf/qwen2.5-0.5b) |
| Qwen3-0.6B-Base (FT) | `Qwen/Qwen3-0.6B-Base` | [`gguf/qwen3-0.6b-base.gguf`](https://huggingface.co/notnotnotnoone/completionist-brain/tree/main/gguf) | [`hf/qwen3-0.6b-base/`](https://huggingface.co/notnotnotnoone/completionist-brain/tree/main/hf/qwen3-0.6b-base) |
| LFM2.5-230M (FT) | `LiquidAI/LFM2.5-230M-Base` | [`gguf/lfm2.5-230m.gguf`](https://huggingface.co/notnotnotnoone/completionist-brain/tree/main/gguf) | [`hf/lfm2.5-230m/`](https://huggingface.co/notnotnotnoone/completionist-brain/tree/main/hf/lfm2.5-230m) |

## Quickstart

Package all four fine-tuned checkpoints into quantized GGUFs for Completionist:

```bash
python package/convert_gguf.py
```

Or run the `/test` blind 4-model arena inside [Completionist](https://github.com/notnotnotnoone/completionist):

```bash
cd ../completionist/engine
uv run completionist-test serve --open
```

To re-upload the unified Hugging Face repository (after `hf auth login`):

```bash
python package/upload_hf_single.py
```

## Data and reproducibility

The 5-bucket training mixture was cleaned from public datasets (assistant/code blocks stripped, with an **8-word shingle leakage guard** against all 600 benchmark contexts):

- [`allenai/WildChat-4.8M`](https://huggingface.co/datasets/allenai/WildChat-4.8M) — English user turns only (weight `0.32`)
- [`knkarthick/samsum`](https://huggingface.co/datasets/knkarthick/samsum) + [`roskoN/dailydialog`](https://huggingface.co/datasets/roskoN/dailydialog) — casual chat (weight `0.13`)
- [`OpenAssistant/oasst2`](https://huggingface.co/datasets/OpenAssistant/oasst2) — English prompter turns (weight `0.20`)
- [`Yale-LILY/aeslc`](https://huggingface.co/datasets/Yale-LILY/aeslc) — email bodies, signatures/quotes stripped (weight `0.15`)
- [`pacovaldez/stackoverflow-questions`](https://huggingface.co/datasets/pacovaldez/stackoverflow-questions) — technical prose, HTML/code stripped (weight `0.20`)

See [`train/OVERVIEW.md`](train/OVERVIEW.md) for the exact shard counts, cleaning rules, and hyperparameters.

## License and credits

MIT, matching the [Completionist](https://github.com/notnotnotnoone/completionist) repository. Built on `HuggingFaceTB/SmolLM2-360M`, `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen3-0.6B-Base`, `LiquidAI/LFM2.5-230M-Base`, and `llama.cpp`.
