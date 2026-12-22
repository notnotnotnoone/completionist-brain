# Results: 22 models, 600 target words each

## Test 1. Right word in top-1 / top-3, words of 5+ letters, by letters typed (all sets pooled)

| model | params | k=0 top1/top3 | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|
| freq | 0M |  0.0 /  0.0 |  0.3 /  2.4 |  7.0 / 17.4 | 26.5 / 54.0 |
| youcoded/next-word-english | 4M |  1.7 /  5.5 | 13.7 / 29.9 | 34.0 / 52.9 | 52.6 / 72.9 |
| EleutherAI/pythia-70m | 70M |  7.9 / 16.2 | 33.3 / 51.5 | 51.9 / 69.4 | 67.7 / 83.2 |
| distilgpt2 | 82M | 10.7 / 19.6 | 35.4 / 56.4 | 55.3 / 74.2 | 72.5 / 86.9 |
| openai-community/gpt2 | 124M | 15.8 / 25.1 | 39.9 / 61.9 | 60.5 / 78.4 | 76.6 / 90.7 |
| sabamaryam/gpt2-next-word-wikitext | 124M | 16.8 / 24.1 | 39.9 / 58.1 | 60.1 / 77.0 | 75.3 / 90.4 |
| facebook/opt-125m | 125M | 16.5 / 24.7 | 40.9 / 63.6 | 58.8 / 77.3 | 76.6 / 90.7 |
| HuggingFaceTB/SmolLM-135M | 135M | 16.8 / 26.1 | 45.0 / 60.5 | 59.8 / 78.0 | 75.3 / 90.4 |
| HuggingFaceTB/SmolLM2-135M | 135M | 16.5 / 27.5 | 45.4 / 63.9 | 61.9 / 79.7 | 76.3 / 89.3 |
| EleutherAI/pythia-160m | 162M | 13.7 / 23.7 | 41.2 / 59.1 | 56.0 / 75.3 | 74.9 / 88.7 |
| ibm-granite/granite-4.0-350m-base | 352M |  7.9 / 14.4 | 18.2 / 25.8 | 26.5 / 34.7 | 34.7 / 47.1 |
| HuggingFaceTB/SmolLM-360M | 362M | 19.6 / 33.7 | 49.5 / 67.4 | 65.6 / 82.1 | 80.1 / 90.4 |
| HuggingFaceTB/SmolLM2-360M | 362M | 20.6 / 36.1 | 49.5 / 71.5 | 66.7 / 84.2 | 81.1 / 93.1 |
| EleutherAI/pythia-410m | 405M | 18.2 / 30.6 | 48.1 / 68.0 | 65.3 / 82.8 | 79.4 / 93.1 |
| Qwen/Qwen2.5-0.5B | 494M | 18.6 / 35.1 | 48.8 / 70.8 | 63.9 / 84.2 | 79.7 / 93.8 |
| Qwen/Qwen3-0.6B-Base | 596M | 21.6 / 36.4 | 51.5 / 70.8 | 66.3 / 85.2 | 81.1 / 93.1 |
| EleutherAI/pythia-1b | 1012M | 19.9 / 36.1 | 52.9 / 71.5 | 68.7 / 86.3 | 82.5 / 94.5 |
| Qwen/Qwen2.5-1.5B | 1544M | 27.5 / 42.6 | 56.4 / 74.2 | 69.4 / 87.6 | 83.8 / 94.8 |
| stabilityai/stablelm-2-1_6b | 1645M | 26.8 / 40.5 | 56.7 / 74.6 | 71.5 / 90.0 | 83.2 / 96.6 |
| HuggingFaceTB/SmolLM2-1.7B | 1711M | 27.5 / 41.9 | 58.1 / 77.7 | 72.5 / 90.0 | 84.9 / 94.8 |
| Qwen/Qwen3-1.7B-Base | 1721M | 28.2 / 42.6 | 56.4 / 75.6 | 72.2 / 88.0 | 83.2 / 93.8 |
| microsoft/phi-2 | 2780M | 27.5 / 40.9 | 53.6 / 76.6 | 71.5 / 86.9 | 83.8 / 94.8 |

## Test 1b. Top-1 after 2 letters, by text type (words of 5+ letters)

| model | formal | casual | email | human |
|---|---|---|---|---|
| freq |  4.0 |  6.4 | 10.2 |  7.7 |
| youcoded/next-word-english | 25.6 | 29.0 | 30.6 | 50.7 |
| EleutherAI/pythia-70m | 52.4 | 43.5 | 44.4 | 65.3 |
| distilgpt2 | 61.0 | 35.5 | 54.2 | 66.7 |
| openai-community/gpt2 | 68.3 | 41.9 | 58.3 | 69.3 |
| sabamaryam/gpt2-next-word-wikitext | 67.1 | 45.2 | 58.3 | 66.7 |
| facebook/opt-125m | 61.0 | 43.5 | 59.7 | 68.0 |
| HuggingFaceTB/SmolLM-135M | 63.4 | 38.7 | 59.7 | 73.3 |
| HuggingFaceTB/SmolLM2-135M | 64.6 | 46.8 | 59.7 | 73.3 |
| EleutherAI/pythia-160m | 58.5 | 40.3 | 58.3 | 64.0 |
| ibm-granite/granite-4.0-350m-base | 18.3 | 16.1 | 52.8 | 18.7 |
| HuggingFaceTB/SmolLM-360M | 69.5 | 48.4 | 61.1 | 80.0 |
| HuggingFaceTB/SmolLM2-360M | 64.6 | 53.2 | 68.1 | 78.7 |
| EleutherAI/pythia-410m | 69.5 | 45.2 | 66.7 | 76.0 |
| Qwen/Qwen2.5-0.5B | 63.4 | 43.5 | 69.4 | 76.0 |
| Qwen/Qwen3-0.6B-Base | 65.9 | 50.0 | 68.1 | 78.7 |
| EleutherAI/pythia-1b | 73.2 | 54.8 | 69.4 | 74.7 |
| Qwen/Qwen2.5-1.5B | 69.5 | 53.2 | 68.1 | 84.0 |
| stabilityai/stablelm-2-1_6b | 72.0 | 59.7 | 72.2 | 80.0 |
| HuggingFaceTB/SmolLM2-1.7B | 73.2 | 61.3 | 70.8 | 82.7 |
| Qwen/Qwen3-1.7B-Base | 72.0 | 51.6 | 73.6 | 88.0 |
| microsoft/phi-2 | 72.0 | 56.5 | 75.0 | 80.0 |

## Test 2. Length cutoff (no confidence gate). Per 100 words: keystrokes saved (net of Tab) / wrong suggestions shown

| model | none | 4+ | 5+ | 6+ | 7+ |
|---|---|---|---|---|---|
| freq | 86 / 241 | 64 / 116 | 54 / 76 | 45 / 57 | 36 / 33 |
| youcoded/next-word-english | 164 / 199 | 134 / 133 | 107 / 97 | 90 / 72 | 71 / 49 |
| EleutherAI/pythia-70m | 216 / 165 | 183 / 116 | 148 / 86 | 121 / 67 | 94 / 46 |
| distilgpt2 | 228 / 154 | 194 / 106 | 159 / 82 | 130 / 66 | 102 / 43 |
| openai-community/gpt2 | 244 / 143 | 208 / 103 | 171 / 77 | 140 / 59 | 111 / 40 |
| sabamaryam/gpt2-next-word-wikitext | 242 / 145 | 208 / 103 | 170 / 80 | 139 / 61 | 110 / 42 |
| facebook/opt-125m | 242 / 147 | 207 / 105 | 170 / 78 | 140 / 59 | 109 / 39 |
| HuggingFaceTB/SmolLM-135M | 249 / 140 | 213 / 101 | 175 / 77 | 144 / 57 | 114 / 39 |
| HuggingFaceTB/SmolLM2-135M | 248 / 137 | 213 / 97 | 172 / 72 | 141 / 55 | 111 / 38 |
| EleutherAI/pythia-160m | 240 / 145 | 205 / 101 | 168 / 76 | 137 / 59 | 107 / 40 |
| ibm-granite/granite-4.0-350m-base | 111 / 283 | 98 / 254 | 86 / 171 | 71 / 136 | 54 / 96 |
| HuggingFaceTB/SmolLM-360M | 261 / 130 | 224 / 92 | 186 / 67 | 152 / 51 | 121 / 37 |
| HuggingFaceTB/SmolLM2-360M | 262 / 128 | 227 / 89 | 184 / 65 | 150 / 50 | 118 / 34 |
| EleutherAI/pythia-410m | 262 / 130 | 226 / 89 | 186 / 66 | 154 / 49 | 122 / 34 |
| Qwen/Qwen2.5-0.5B | 260 / 130 | 224 / 91 | 183 / 68 | 152 / 52 | 119 / 37 |
| Qwen/Qwen3-0.6B-Base | 266 / 125 | 229 / 90 | 189 / 66 | 155 / 49 | 123 / 34 |
| EleutherAI/pythia-1b | 267 / 125 | 231 / 87 | 191 / 64 | 156 / 48 | 124 / 33 |
| Qwen/Qwen2.5-1.5B | 280 / 117 | 243 / 83 | 200 / 63 | 165 / 49 | 129 / 34 |
| stabilityai/stablelm-2-1_6b | 282 / 111 | 244 / 78 | 198 / 58 | 163 / 45 | 127 / 31 |
| HuggingFaceTB/SmolLM2-1.7B | 283 / 114 | 246 / 81 | 202 / 57 | 164 / 44 | 130 / 32 |
| Qwen/Qwen3-1.7B-Base | 278 / 116 | 242 / 82 | 199 / 61 | 163 / 47 | 128 / 34 |
| microsoft/phi-2 | 280 / 116 | 242 / 86 | 199 / 64 | 164 / 48 | 129 / 34 |

## Test 3. Confidence gate for trust: lowest cutoff where a shown suggestion is right 75% of the time (5+ letter words)

| model | cutoff | keystrokes saved /100 words | wrong shown /100 | right shown /100 | precision |
|---|---|---|---|---|---|
| freq | 0.60 | 18 | 2 | 9 | 82.0% |
| youcoded/next-word-english | 0.70 | 68 | 6 | 24 | 79.8% |
| EleutherAI/pythia-70m | 0.70 | 111 | 9 | 32 | 77.5% |
| distilgpt2 | 0.70 | 122 | 8 | 33 | 79.5% |
| openai-community/gpt2 | 0.60 | 144 | 12 | 38 | 75.3% |
| sabamaryam/gpt2-next-word-wikitext | 0.70 | 132 | 9 | 35 | 78.8% |
| facebook/opt-125m | 0.70 | 129 | 9 | 34 | 79.5% |
| HuggingFaceTB/SmolLM-135M | 0.70 | 136 | 9 | 35 | 79.0% |
| HuggingFaceTB/SmolLM2-135M | 0.70 | 139 | 7 | 36 | 84.4% |
| EleutherAI/pythia-160m | 0.70 | 125 | 8 | 34 | 80.6% |
| ibm-granite/granite-4.0-350m-base | never reached | 43 | 143 | 16 | 10.0% |
| HuggingFaceTB/SmolLM-360M | 0.70 | 150 | 10 | 37 | 78.3% |
| HuggingFaceTB/SmolLM2-360M | 0.60 | 163 | 13 | 39 | 75.2% |
| EleutherAI/pythia-410m | 0.70 | 149 | 8 | 37 | 83.2% |
| Qwen/Qwen2.5-0.5B | 0.70 | 153 | 9 | 37 | 80.6% |
| Qwen/Qwen3-0.6B-Base | 0.70 | 154 | 8 | 38 | 83.4% |
| EleutherAI/pythia-1b | 0.60 | 166 | 12 | 40 | 77.0% |
| Qwen/Qwen2.5-1.5B | 0.60 | 179 | 13 | 41 | 75.5% |
| stabilityai/stablelm-2-1_6b | 0.60 | 180 | 13 | 41 | 76.1% |
| HuggingFaceTB/SmolLM2-1.7B | 0.60 | 183 | 10 | 42 | 79.9% |
| Qwen/Qwen3-1.7B-Base | 0.70 | 171 | 9 | 40 | 81.7% |
| microsoft/phi-2 | 0.70 | 174 | 9 | 40 | 81.3% |

## Test 4. Speed on the Colab T4 (relative only: dominated by Python and kernel-launch overhead)

| model | params | median ms | p95 ms |
|---|---|---|---|
| freq | 0M | 0 | 0 |
| youcoded/next-word-english | 4M | 58 | 183 |
| EleutherAI/pythia-70m | 70M | 80 | 137 |
| distilgpt2 | 82M | 62 | 89 |
| openai-community/gpt2 | 124M | 95 | 155 |
| sabamaryam/gpt2-next-word-wikitext | 124M | 57 | 80 |
| facebook/opt-125m | 125M | 88 | 133 |
| HuggingFaceTB/SmolLM-135M | 135M | 306 | 471 |
| HuggingFaceTB/SmolLM2-135M | 135M | 308 | 468 |
| EleutherAI/pythia-160m | 162M | 114 | 270 |
| ibm-granite/granite-4.0-350m-base | 352M | 181 | 247 |
| HuggingFaceTB/SmolLM-360M | 362M | 339 | 524 |
| HuggingFaceTB/SmolLM2-360M | 362M | 276 | 498 |
| EleutherAI/pythia-410m | 405M | 105 | 148 |
| Qwen/Qwen2.5-0.5B | 494M | 288 | 402 |
| Qwen/Qwen3-0.6B-Base | 596M | 230 | 319 |
| EleutherAI/pythia-1b | 1012M | 132 | 210 |
| Qwen/Qwen2.5-1.5B | 1544M | 301 | 453 |
| stabilityai/stablelm-2-1_6b | 1645M | 220 | 340 |
| HuggingFaceTB/SmolLM2-1.7B | 1711M | 256 | 546 |
| Qwen/Qwen3-1.7B-Base | 1721M | 382 | 575 |
| microsoft/phi-2 | 2780M | 291 | 453 |

## Test 5. Flicker: times what is on screen changes, per 100 words (5+ letters). Ungated = show the top guess whatever its confidence

| model | ungated | ungated + sticky | gated at 0.5 | gated + sticky |
|---|---|---|---|---|
| freq | 98 | 98 | 22 | 22 |
| youcoded/next-word-english | 125 | 125 | 50 | 50 |
| EleutherAI/pythia-70m | 121 | 121 | 61 | 61 |
| distilgpt2 | 119 | 119 | 64 | 64 |
| openai-community/gpt2 | 117 | 117 | 62 | 62 |
| sabamaryam/gpt2-next-word-wikitext | 118 | 118 | 63 | 63 |
| facebook/opt-125m | 116 | 116 | 65 | 65 |
| HuggingFaceTB/SmolLM-135M | 116 | 116 | 64 | 64 |
| HuggingFaceTB/SmolLM2-135M | 110 | 110 | 60 | 60 |
| EleutherAI/pythia-160m | 113 | 113 | 64 | 64 |
| ibm-granite/granite-4.0-350m-base | 47 | 47 | 26 | 26 |
| HuggingFaceTB/SmolLM-360M | 108 | 108 | 64 | 64 |
| HuggingFaceTB/SmolLM2-360M | 106 | 106 | 62 | 62 |
| EleutherAI/pythia-410m | 108 | 108 | 63 | 63 |
| Qwen/Qwen2.5-0.5B | 106 | 106 | 62 | 62 |
| Qwen/Qwen3-0.6B-Base | 109 | 109 | 64 | 64 |
| EleutherAI/pythia-1b | 108 | 108 | 64 | 64 |
| Qwen/Qwen2.5-1.5B | 108 | 108 | 62 | 62 |
| stabilityai/stablelm-2-1_6b | 99 | 99 | 64 | 64 |
| HuggingFaceTB/SmolLM2-1.7B | 99 | 99 | 59 | 59 |
| Qwen/Qwen3-1.7B-Base | 102 | 102 | 62 | 62 |
| microsoft/phi-2 | 106 | 106 | 69 | 69 |
