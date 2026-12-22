import json, urllib.request
ids = [
"HuggingFaceTB/SmolLM2-360M","HuggingFaceTB/SmolLM2-135M","HuggingFaceTB/SmolLM-135M","HuggingFaceTB/SmolLM-360M",
"Qwen/Qwen3-0.6B-Base","Qwen/Qwen2.5-0.5B","Qwen/Qwen2-0.5B","Qwen/Qwen3.5-0.8B","Qwen/Qwen3.5-0.8B-Base",
"Qwen/Qwen3-1.7B-Base","Qwen/Qwen2.5-1.5B","Qwen/Qwen3-4B-Base",
"ibm-granite/granite-4.0-h-350m-base","ibm-granite/granite-4.0-350m-base","ibm-granite/granite-4.0-h-350m",
"LiquidAI/LFM2-350M","LiquidAI/LFM2-700M","LiquidAI/LFM2-1.2B","LiquidAI/LFM3-1.7B",
"state-spaces/mamba2-130m","state-spaces/mamba2-370m","fla-hub/rwkv7-0.1B-world","fla-hub/rwkv7-0.4B-world",
"NagaYu/halfword-100m","chartreuse-verte/orb-human-typeahead-350m-v1.2",
"roneneldan/TinyStories-1M","roneneldan/TinyStories-8M","roneneldan/TinyStories-33M",
"EleutherAI/gpt-neo-125M","EleutherAI/pythia-70m","EleutherAI/pythia-160m","EleutherAI/pythia-410m","EleutherAI/pythia-1b",
"openai-community/gpt2","openai-community/gpt2-medium","distilgpt2","facebook/opt-125m","facebook/opt-350m",
"bigscience/bloom-560m","cerebras/Cerebras-GPT-111M","cerebras/Cerebras-GPT-256M",
"Salesforce/codegen-350M-mono","bigcode/tiny_starcoder_py","stabilityai/stablelm-2-1_6b",
"microsoft/phi-2","TinyLlama/TinyLlama_v1.1","HuggingFaceTB/SmolLM2-1.7B","HuggingFaceTB/SmolLM-1.7B",
"allenai/OLMo-2-0425-1B","allenai/OLMo-1B-hf","microsoft/bitnet-b1.58-2B-4T","ibm-granite/granite-3.1-2b-base",
"ibm-granite/granite-3.0-2b-base","google/gemma-3-270m","google/gemma-3-270m-it","google/gemma-2-2b",
"microsoft/Phi-3-mini-4k-instruct","Qwen/Qwen3-0.6B","Qwen/Qwen3.5-2B","Qwen/Qwen3.5-2B-Base",
"paperweight/tinynext","tmickleydoyle/ghost-typer","youcoded/next-word-english"
]
out=[]
for m in ids:
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{m}", timeout=15) as r:
            j=json.load(r)
        files=[s["rfilename"] for s in j.get("siblings",[])]
        cfg=[f for f in files if f=="config.json"]
        arch=None; sst=False
        if cfg:
            try:
                with urllib.request.urlopen(f"https://huggingface.co/{m}/raw/main/config.json", timeout=15) as r:
                    c=json.load(r)
                arch=",".join(c.get("architectures",[])) or c.get("model_type")
            except Exception as e: arch="ERR:"+str(e)[:40]
        out.append((m, j.get("gated"), j.get("pipeline_tag"), arch, sum(1 for f in files if f.endswith(".safetensors")), len(files)))
    except Exception as e:
        out.append((m, "MISSING", str(e)[:60], "", 0, 0))
for o in out: print("\t".join(map(str,o)))
