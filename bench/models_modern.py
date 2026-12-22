CONTROLS = [
    "HuggingFaceTB/SmolLM2-360M",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen3-0.6B-Base",
]
MODERN_DENSE = [
    "ibm-granite/granite-4.0-350m-base",
    "google/gemma-3-270m",
    "facebook/MobileLLM-R1-360M-base",
    "facebook/MobileLLM-R1-140M-base",
]
MODERN_HYBRIDS = [
    "Qwen/Qwen3.5-0.8B-Base",
    "LiquidAI/LFM2.5-350M-Base",
    "LiquidAI/LFM2.5-230M-Base",
    "ibm-granite/granite-4.0-h-350m-base",
    "tiiuae/Falcon-H1-0.5B-Base",
]
GATED = {
    "google/gemma-3-270m",
    "facebook/MobileLLM-R1-360M-base",
    "facebook/MobileLLM-R1-140M-base",
}
MODELS = CONTROLS + MODERN_DENSE + MODERN_HYBRIDS
