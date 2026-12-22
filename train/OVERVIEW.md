# Completionist training run (first pass)

## Models trained

Four finalists trained on the same cleaned human-text mixture (LoRA r=32, 2.0M tokens each):
- `HuggingFaceTB/SmolLM2-360M`
- `Qwen/Qwen2.5-0.5B`
- `Qwen/Qwen3-0.6B-Base`
- `LiquidAI/LFM2.5-230M-Base` (fast hybrid finalist; substituted for `ibm-granite/granite-4.0-h-350m-base`)

`ibm-granite/granite-4.0-h-350m-base` is the Stage 1b score leader (183.5 saved / 22.2 wrong at gate65) but could
not be trained on the available Colab T4: forward works with the mamba-ssm Triton kernels (0.15 s for a 2×64 batch),
while backward through LoRA hangs (mamba/conv1d backward kernel/Triton path on T4; reference PyTorch fallback is
~0.8 s/batch forward and far too slow to train). L4/A100 allocations were unavailable (Service Unavailable).
It remains the top untrained candidate for a future L4/A100 run.

## Datasets downloaded (raw, on Colab disk)

| bucket | repo | raw size | files |
|---|---|---:|---:|
| wildchat | allenai/WildChat-4.8M | 15.28 GB | 261 |
| casual | knkarthick/samsum + roskoN/dailydialog | 0.01 GB | 33 |
| oasst | OpenAssistant/oasst2 | 0.07 GB | 9 |
| email | Yale-LILY/aeslc | 0.01 GB | 12 |
| tech | pacovaldez/stackoverflow-questions | 2.38 GB | 135 |

## Cleaning rules applied

- **WildChat**: English only, `role == "user"` turns only, assistant replies dropped. 86 shards downloaded; 12
  representative shards cleaned for the dense-training mixture (459,024 train / 9,356 val docs, 356.1M chars);
  4 shards cleaned for the LFM2 mix (157,554 train / 3,178 val, 111.8M chars).
- **Casual**: SAMSum + DailyDialog; speaker labels stripped; 28,895 train / 589 val docs (12.9M chars).
- **OASST2**: `lang == "en"`, `role == "prompter"`, deleted/synthetic removed; 20,814 train / 430 val (2.83M chars).
- **AESLC**: signatures, quoted lines and forwarded/original-message chains stripped; 15,662 train / 315 val (10.8M chars).
- **StackOverflow**: HTML tags, `<pre>/<code>/<script>/<style>` blocks and fenced code removed; title + body kept;
  810,382 train / 16,540 val docs (466.2M chars) from 10 of 19 train shards (plus 242,777 docs / 3 shards for the LFM2 mix).
- **Leakage guard**: any document containing an 8-word shingle from any of the 600 benchmark target contexts was dropped.

## Token mixture (per model)

`TRAIN_TOKEN_BUDGET=2.5M` tokens/model by mixture weights: WildChat 0.32, casual 0.13, OASST 0.20, email 0.15, tech 0.20.
Actual per-model totals ~2.52M tokens; validation ~0.26–0.30M tokens per model.

## Training recipe

- LoRA r=32, alpha=64, dropout=0.05, `target_modules="all-linear"`, task `CAUSAL_LM`; trainable ~7.8–20.2M params.
- Standard causal-LM cross-entropy on random 128-token windows sampled from the 5-bucket mixture.
- 2,000,000 tokens/model = 976 steps, batch 16×128, AdamW LR 2e-4, 5% linear warmup + cosine to 10%, grad clip 1.0.
- Hardware: Colab T4 16 GB, fp16 + GradScaler (bf16 on L4/A100 when available).
- Adapters merged into base weights; checkpoints saved under `finetuned/<slug>/` and evaluated on the exact same
  600 targets with fastlab.

## Results (base -> fine-tuned, exact same 600 targets)

| model | top1@k2 | top3@k2 | gate65 saved/wrong | gate75 saved/wrong | val loss before -> after |
|---|---|---|---|---|---|
| SmolLM2-360M | 67.4% -> **68.4%** | 84.7% -> 84.0% | 177.8/22.8 -> **184.5/23.3** | 168.8/13.3 -> 168.2/13.2 | 3.210 -> 2.754 |
| Qwen2.5-0.5B | 66.8% -> **68.1%** | 85.0% -> **86.0%** | 177.5/22.7 -> 176.5/22.5 | 160.2/12.8 -> 158.7/12.7 | 3.257 -> 2.875 |
| Qwen3-0.6B-Base | 65.8% -> **67.1%** | 84.0% -> 84.0% | 177.7/22.3 -> 175.2/21.8 | 163.8/13.2 -> 163.7/12.5 | 3.262 -> 2.864 |
| LFM2.5-230M-Base | 59.6% -> 58.6% | 75.6% -> **79.1%** | 151.2/20.0 -> 147.5/19.7 | 137.2/11.3 -> **139.8/11.8** | 6.301 -> 3.376 |

Takeaways: validation loss dropped substantially; top-1 after 2 letters improved +1.0 to +1.3 points for all three
dense models; SmolLM2-360M is the clear winner at the 65% gate (+6.7 saved) while Qwen2.5/Qwen3 gained raw accuracy
but slightly lost gated savings until recalibrated; LFM2.5-230M gained top-3 and 75%-gate savings. This is a first
2M-token LoRA pass — a longer run / post-training calibration would be the next step.
