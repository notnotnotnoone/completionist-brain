MODELS = [
    # incumbent small base models + siblings
    "HuggingFaceTB/SmolLM2-135M",
    "HuggingFaceTB/SmolLM2-360M",
    "HuggingFaceTB/SmolLM-135M",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2-0.5B",
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-0.6B",
    # classics / oddballs
    "openai-community/gpt2",
    "sshleifer/tiny-gpt2",
    "openai-community/gpt2-medium",
    "microsoft/DialoGPT-small",
    "microsoft/DialoGPT-medium",
    "EleutherAI/pythia-14m",
    "EleutherAI/pythia-31m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "facebook/opt-125m",
    "facebook/opt-350m",
    "bigscience/bloom-560m",
    "EleutherAI/gpt-neo-125M",
    # tiny / synthetic / control
    "roneneldan/TinyStories-1M",
    "roneneldan/TinyStories-3M",
    "roneneldan/TinyStories-8M",
    "roneneldan/TinyStories-28M",
    "roneneldan/TinyStories-33M",
    "hf-internal-testing/tiny-random-LlamaForCausalLM",
    # specialised / domain
    "Salesforce/codegen-350M-mono",
    "bigcode/tiny_starcoder_py",
    "ai-forever/rugpt3small_based_on_gpt2",
    # new architectures / weird / long shots (loadable without extra kernels)
    "LiquidAI/LFM2-350M",
    "LiquidAI/LFM2-700M",
    "chartreuse-verte/orb-human-typeahead-350m-v1.2",
    "NagaYu/halfword-100m",
]

# Found but not runnable in this stock Colab env:
# - ibm-granite/granite-4.0-h-350m-base: runs, but falls back to reference selective_state_update
#   (no mamba_ssm kernels) and its per-row recurrent state is ~24MB -> too slow for a 15 min sweep.
# - fla-hub/rwkv7-0.4B-world: needs `fla` package (not installed).
EXTRAS_NEEDING_KERNELS = [
    "ibm-granite/granite-4.0-h-350m-base",
    "fla-hub/rwkv7-0.4B-world",
]
