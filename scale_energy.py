import os
import gc
import time
import requests
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from codecarbon import EmissionsTracker

OUT_DIR = "results_scaled"
os.makedirs(OUT_DIR, exist_ok=True)
TRIALS_CSV = os.path.join(OUT_DIR, "energy_trials.csv")
SUMMARY_CSV = os.path.join(OUT_DIR, "energy_summary_scaled.csv")

NUM_TRIALS = 3
COOLDOWN_SECS = 15
OLLAMA_URL = "http://localhost:11434/api/generate"

PROMPTS = [
    "Explain the second law of thermodynamics in three concise sentences.",
    "Write a Python function to compute the nth Fibonacci number iteratively.",
    "A train travels 120 miles in 2 hours, then 180 miles in 3 hours. What is its average speed?",
    "Summarize the main differences between TCP and UDP.",
    "What causes inflation in a modern economy? Give three key factors.",
] * 4

MODELS = [
    {
        "short": "Qwen2.5-3B",
        "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "gguf": {
            "GGUF_Q8_0": ("qwen25-3b-q8", r"D:\AI_Models\qwen2.5-3b-instruct-q8_0.gguf"),
            "GGUF_Q4_K_M": ("qwen25-3b-q4", r"D:\AI_Models\qwen2.5-3b-instruct-q4_k_m.gguf"),
        },
    },
    {
        "short": "Phi-3.5-mini",
        "hf_id": "microsoft/Phi-3.5-mini-instruct",
        "gguf": {
            "GGUF_Q8_0": ("phi35-q8", r"D:\AI_Models\Phi-3.5-mini-instruct-Q8_0.gguf"),
            "GGUF_Q4_K_M": ("phi35-q4", r"D:\AI_Models\Phi-3.5-mini-instruct-Q4_K_M.gguf"),
        },
    },
]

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

def load_completed():
    if os.path.exists(TRIALS_CSV):
        df = pd.read_csv(TRIALS_CSV)
        return set(zip(df["Model_Short"], df["Precision"], df["Trial"]))
    return set()

def append_trial(row):
    df = pd.DataFrame([row])
    header = not os.path.exists(TRIALS_CSV)
    df.to_csv(TRIALS_CSV, mode="a", header=header, index=False)

completed = load_completed()

for m in MODELS:
    short_name = m["short"]
    hf_id = m["hf_id"]
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    # --- 1. Hugging Face / bitsandbytes ---
    for prec, quant_config in HF_CONFIGS.items():
        pending_trials = [t for t in range(1, NUM_TRIALS + 1) if (short_name, prec, t) not in completed]
        if not pending_trials:
            print(f"[SKIP] {short_name} | {prec} (all {NUM_TRIALS} trials done)")
            continue

        print(f"\n{'='*55}\nLoading {short_name} [{prec}] for trials {pending_trials}...\n{'='*55}")
        load_kwargs = {"device_map": "auto", "dtype": torch.float16}
        if quant_config is not None:
            load_kwargs["quantization_config"] = quant_config

        model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
        vram_gb = model.get_memory_footprint() / (1024 ** 3)

        # Warmup
        warmup = tokenizer("Hello", return_tensors="pt").to("cuda")
        with torch.no_grad():
            _ = model.generate(**warmup, max_new_tokens=10)
        torch.cuda.synchronize()

        for trial in pending_trials:
            tracker = EmissionsTracker(
                project_name=f"{short_name}_{prec}_T{trial}",
                measure_power_secs=1,
                output_dir=OUT_DIR,
                log_level="error",
            )
            total_tokens = 0
            tracker.start()
            start_time = time.time()

            pbar = tqdm(PROMPTS, desc=f"{short_name} {prec} [T{trial}/{NUM_TRIALS}]", unit="prompt", colour="green")
            for prompt in pbar:
                inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                total_tokens += outputs.shape[1] - inputs["input_ids"].shape[1]
                pbar.set_postfix(tok_s=f"{total_tokens/(time.time()-start_time):.1f}")

            torch.cuda.synchronize()
            elapsed = time.time() - start_time
            emissions_kg = tracker.stop()
            energy_j = tracker._total_energy.kWh * 3_600_000

            append_trial({
                "Model_Short": short_name,
                "Precision": prec,
                "Trial": trial,
                "VRAM_GB": round(vram_gb, 2),
                "Total_Tokens": total_tokens,
                "Time_s": round(elapsed, 2),
                "Throughput_tok_s": round(total_tokens / elapsed, 2),
                "Energy_Joules": round(energy_j, 2),
                "Joules_per_Token": round(energy_j / total_tokens, 4),
                "CO2_g": round(emissions_kg * 1000, 4),
            })
            completed.add((short_name, prec, trial))
            time.sleep(COOLDOWN_SECS)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # --- 2. Ollama / GGUF ---
    for prec, (ollama_tag, file_path) in m["gguf"].items():
        pending_trials = [t for t in range(1, NUM_TRIALS + 1) if (short_name, prec, t) not in completed]
        if not pending_trials:
            print(f"[SKIP] {short_name} | {prec} (all {NUM_TRIALS} trials done)")
            continue

        print(f"\n{'='*55}\nLoading {short_name} [{prec}] ({ollama_tag}) for trials {pending_trials}...\n{'='*55}")
        file_size_gb = os.path.getsize(file_path) / (1024 ** 3)

        # Warmup
        requests.post(OLLAMA_URL, json={
            "model": ollama_tag, "prompt": "Hello", "stream": False,
            "options": {"num_predict": 10, "temperature": 0.0}
        }).raise_for_status()

        for trial in pending_trials:
            tracker = EmissionsTracker(
                project_name=f"{short_name}_{prec}_T{trial}",
                measure_power_secs=1,
                output_dir=OUT_DIR,
                log_level="error",
            )
            total_tokens = 0
            tracker.start()
            start_time = time.time()

            pbar = tqdm(PROMPTS, desc=f"{short_name} {prec} [T{trial}/{NUM_TRIALS}]", unit="prompt", colour="cyan")
            for prompt in pbar:
                resp = requests.post(OLLAMA_URL, json={
                    "model": ollama_tag, "prompt": prompt, "stream": False,
                    "options": {"num_predict": 128, "temperature": 0.0}
                }).json()
                total_tokens += resp.get("eval_count", 0)
                pbar.set_postfix(tok_s=f"{total_tokens/(time.time()-start_time):.1f}")

            elapsed = time.time() - start_time
            emissions_kg = tracker.stop()
            energy_j = tracker._total_energy.kWh * 3_600_000

            append_trial({
                "Model_Short": short_name,
                "Precision": prec,
                "Trial": trial,
                "VRAM_GB": round(file_size_gb, 2),
                "Total_Tokens": total_tokens,
                "Time_s": round(elapsed, 2),
                "Throughput_tok_s": round(total_tokens / elapsed, 2),
                "Energy_Joules": round(energy_j, 2),
                "Joules_per_Token": round(energy_j / total_tokens, 4),
                "CO2_g": round(emissions_kg * 1000, 4),
            })
            completed.add((short_name, prec, trial))
            time.sleep(COOLDOWN_SECS)

        requests.post(OLLAMA_URL, json={"model": ollama_tag, "keep_alive": 0})
        time.sleep(3)

# --- 3. Aggregate Mean ± SD ---
trials_df = pd.read_csv(TRIALS_CSV)
summary = trials_df.groupby(["Model_Short", "Precision"], sort=False).agg(
    VRAM_GB=("VRAM_GB", "mean"),
    Throughput_Mean=("Throughput_tok_s", "mean"),
    Throughput_SD=("Throughput_tok_s", "std"),
    Joules_Mean=("Joules_per_Token", "mean"),
    Joules_SD=("Joules_per_Token", "std"),
    CO2_Mean_g=("CO2_g", "mean"),
    CO2_SD_g=("CO2_g", "std"),
).reset_index().round(4)

summary.to_csv(SUMMARY_CSV, index=False)
print("\n=== SCALED 3-TRIAL ENERGY SUMMARY (Mean ± SD) ===")
print(summary.to_string(index=False))