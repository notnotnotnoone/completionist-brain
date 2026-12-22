import subprocess, os
os.makedirs("/content/out", exist_ok=True)
A = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "distilgpt2", "openai-community/gpt2", "facebook/opt-125m",
     "HuggingFaceTB/SmolLM-135M", "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM-360M", "HuggingFaceTB/SmolLM2-360M",
     "Qwen/Qwen2.5-0.5B", "Qwen/Qwen3-0.6B-Base", "EleutherAI/pythia-410m", "ibm-granite/granite-4.0-350m-base",
     "Harleluy/qwen-model-predictive-text-V3", "sabamaryam/gpt2-next-word-wikitext"]
B = ["HuggingFaceTB/SmolLM2-1.7B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen3-1.7B-Base", "TinyLlama/TinyLlama_v1.1", "EleutherAI/pythia-1b",
     "stabilityai/stablelm-2-1_6b", "microsoft/phi-2", "Qwen/Qwen2.5-3B", "HuggingFaceTB/SmolLM3-3B-Base", "Qwen/Qwen3-4B-Base"]
for tag, models in (("A", A), ("B", B)):
    log = open(f"/content/out/progress_{tag}.log", "w")
    subprocess.Popen(["python", "/content/run_all.py", *models], stdout=log, stderr=subprocess.STDOUT, cwd="/content", start_new_session=True)
print("launched", len(A), "+", len(B), "models")
