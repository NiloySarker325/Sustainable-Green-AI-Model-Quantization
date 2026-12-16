import os
import gc
import time
import requests
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from codecarbon import EmissionsTracker

OUT_DIR = "results/phi35"
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_ID = "microsoft/Phi-3.5-mini-instruct"
OLLAMA_URL = "http://localhost:11434/api/generate"

PROMPTS = [
    "Explain the second law of thermodynamics in three concise sentences.",
    "Write a Python function to compute the nth Fibonacci number iteratively.",
    "A train travels 120 miles in 2 hours, then 180 miles in 3 hours. What is its average speed?",
    "Summarize the main differences between TCP and UDP.",
    "What causes inflation in a modern economy? Give three key factors.",
] * 4

HF_CONFIGS = {
    "FP16": None,
    "8-bit": BitsAndBytesConfig(load_in_8bit=True),
    "4-bit_NF4": BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ),
}

GGUF_MODELS = {
    "GGUF_Q8_0": ("phi35-q8", r"D:\AI_Models\Phi-3.5-mini-instruct-Q8_0.gguf"),
    "GGUF_Q4_K_M": ("phi35-q4", r"D:\AI_Models\Phi-3.5-mini-instruct-Q4_K_M.gguf"),
}

results = []
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# --- 1. Hugging Face / bitsandbytes Runs ---
for name, quant_config in HF_CONFIGS.items():
    print(f"\n{'='*50}\nLoading {MODEL_ID} [{name}]...\n{'='*50}")
    load_kwargs = {"device_map": "auto", "dtype": torch.float16}
    if quant_config is not None:
        load_kwargs["quantization_config"] = quant_config

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    vram_gb = model.get_memory_footprint() / (1024 ** 3)
    print(f"Model Memory Footprint: {vram_gb:.2f} GB")

    warmup = tokenizer("Hello", return_tensors="pt").to("cuda")
    with torch.no_grad():
        _ = model.generate(**warmup, max_new_tokens=10)
    torch.cuda.synchronize()

    tracker = EmissionsTracker(project_name=f"Phi35_{name}", measure_power_secs=1, output_dir=OUT_DIR, log_level="error")
    total_tokens = 0
    tracker.start()
    start_time = time.time()

    pbar = tqdm(PROMPTS, desc=f"Profiling {name}", unit="prompt", colour="green")
    for prompt in pbar:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        total_tokens += outputs.shape[1] - inputs["input_ids"].shape[1]
        pbar.set_postfix(tokens=total_tokens, speed=f"{total_tokens/(time.time()-start_time):.1f} tok/s")

    torch.cuda.synchronize()
    elapsed_time = time.time() - start_time
    emissions_kg = tracker.stop()
    energy_joules = tracker._total_energy.kWh * 3_600_000

    results.append({
        "Model": MODEL_ID, "Precision": name, "VRAM_GB": round(vram_gb, 2),
        "Total_Tokens": total_tokens, "Time_s": round(elapsed_time, 2),
        "Throughput_tok_s": round(total_tokens / elapsed_time, 2),
        "Energy_Joules": round(energy_joules, 2),
        "Joules_per_Token": round(energy_joules / total_tokens, 4),
        "CO2_g": round(emissions_kg * 1000, 4),
    })

    del model
    gc.collect()
    torch.cuda.empty_cache()

# --- 2. Ollama / GGUF Runs ---
for name, (ollama_tag, file_path) in GGUF_MODELS.items():
    print(f"\n{'='*50}\nLoading {name} ({ollama_tag})...\n{'='*50}")
    file_size_gb = os.path.getsize(file_path) / (1024 ** 3)
    print(f"Model File Size: {file_size_gb:.2f} GB")

    requests.post(OLLAMA_URL, json={"model": ollama_tag, "prompt": "Hello", "stream": False, "options": {"num_predict": 10, "temperature": 0.0}}).raise_for_status()

    tracker = EmissionsTracker(project_name=f"Phi35_{name}", measure_power_secs=1, output_dir=OUT_DIR, log_level="error")
    total_tokens = 0
    tracker.start()
    start_time = time.time()

    pbar = tqdm(PROMPTS, desc=f"Profiling {name}", unit="prompt", colour="cyan")
    for prompt in pbar:
        resp = requests.post(OLLAMA_URL, json={"model": ollama_tag, "prompt": prompt, "stream": False, "options": {"num_predict": 128, "temperature": 0.0}}).json()
        total_tokens += resp.get("eval_count", 0)
        pbar.set_postfix(tokens=total_tokens, speed=f"{total_tokens/(time.time()-start_time):.1f} tok/s")

    elapsed_time = time.time() - start_time
    emissions_kg = tracker.stop()
    energy_joules = tracker._total_energy.kWh * 3_600_000

    results.append({
        "Model": MODEL_ID, "Precision": name, "VRAM_GB": round(file_size_gb, 2),
        "Total_Tokens": total_tokens, "Time_s": round(elapsed_time, 2),
        "Throughput_tok_s": round(total_tokens / elapsed_time, 2),
        "Energy_Joules": round(energy_joules, 2),
        "Joules_per_Token": round(energy_joules / total_tokens, 4),
        "CO2_g": round(emissions_kg * 1000, 4),
    })

    requests.post(OLLAMA_URL, json={"model": ollama_tag, "keep_alive": 0})
    time.sleep(2)

df = pd.DataFrame(results)
df.to_csv(os.path.join(OUT_DIR, "energy_summary.csv"), index=False)
print("\nPhi-3.5-mini Energy Summary:")
print(df.to_string(index=False))