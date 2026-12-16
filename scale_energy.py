import os
import gc
import json
import time
import argparse
import platform
import requests
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from codecarbon import EmissionsTracker

OLLAMA_BASE = "http://127.0.0.1:11434"
OLLAMA_GEN_URL = f"{OLLAMA_BASE}/api/generate"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE}/api/tags"

PROMPTS = [
    "Explain the second law of thermodynamics in three concise sentences.",
    "Write a Python function to compute the nth Fibonacci number iteratively.",
    "A train travels 120 miles in 2 hours, then 180 miles in 3 hours. What is its average speed?",
    "Summarize the main differences between TCP and UDP.",
    "What causes inflation in a modern economy? Give three key factors.",
] * 4

def get_models(llama_repo):
    return [
        {
            "short": "SmolLM2-1.7B",
            "hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "gguf": {
                "GGUF_Q8_0": ["smollm2-q8", "hf.co/bartowski/SmolLM2-1.7B-Instruct-GGUF:Q8_0"],
                "GGUF_Q4_K_M": ["smollm2-q4", "hf.co/bartowski/SmolLM2-1.7B-Instruct-GGUF:Q4_K_M"],
            },
        },
        {
            "short": "Qwen2.5-3B",
            "hf_id": "Qwen/Qwen2.5-3B-Instruct",
            "gguf": {
                "GGUF_Q8_0": ["qwen25-3b-q8", "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q8_0"],
                "GGUF_Q4_K_M": ["qwen25-3b-q4", "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"],
            },
        },
        {
            "short": "Llama-3.2-3B",
            "hf_id": llama_repo,
            "gguf": {
                "GGUF_Q8_0": ["llama32-3b-q8", "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q8_0"],
                "GGUF_Q4_K_M": ["llama32-3b-q4", "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"],
            },
        },
        {
            "short": "Phi-3.5-mini",
            "hf_id": "microsoft/Phi-3.5-mini-instruct",
            "gguf": {
                "GGUF_Q8_0": ["phi35-q8", "hf.co/bartowski/Phi-3.5-mini-instruct-GGUF:Q8_0"],
                "GGUF_Q4_K_M": ["phi35-q4", "hf.co/bartowski/Phi-3.5-mini-instruct-GGUF:Q4_K_M"],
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

def save_hardware_info(out_dir, machine_label):
    ram_gb = None
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except ImportError:
        pass

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU-only)"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

    info = {
        "machine_label": machine_label,
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor(),
        "ram_gb": ram_gb,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    with open(os.path.join(out_dir, "hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"[INFO] Logged hardware specs -> {gpu_name} ({vram_gb} GB VRAM) | RAM: {ram_gb} GB")

def get_ollama_installed():
    resp = requests.get(OLLAMA_TAGS_URL, timeout=10)
    resp.raise_for_status()
    return {m["name"]: m.get("size", 0) / (1024 ** 3) for m in resp.json().get("models", [])}

def resolve_ollama_tag(candidates, installed_map):
    for tag in candidates:
        for exact in (tag, f"{tag}:latest"):
            if exact in installed_map:
                return exact, installed_map[exact]
    return None, 0.0

def load_completed(trials_csv):
    if os.path.exists(trials_csv):
        df = pd.read_csv(trials_csv)
        return set(zip(df["Model_Short"], df["Precision"], df["Trial"]))
    return set()

def append_trial(trials_csv, row):
    df = pd.DataFrame([row])
    header = not os.path.exists(trials_csv)
    df.to_csv(trials_csv, mode="a", header=header, index=False)

def main():
    parser = argparse.ArgumentParser(description="Portable 4-model Green AI energy profiler")
    parser.add_argument("--out", default="results_scaled", help="Output directory (default: results_scaled)")
    parser.add_argument("--machine", default="primary_rtx4070", help="Machine tag saved in hardware_info.json")
    parser.add_argument("--mode", choices=["full", "gguf_only"], default="full", help="full (HF+GGUF) or gguf_only (CPU/low-spec)")
    parser.add_argument("--trials", type=int, default=3, help="Number of trials per config (default: 3)")
    parser.add_argument("--cooldown", type=int, default=15, help="Cooldown seconds between trials (default: 15)")
    parser.add_argument("--models", nargs="+", default=None, help="Optional subset of model short names")
    parser.add_argument("--llama-repo", default="meta-llama/Llama-3.2-3B-Instruct", help="HF repo for Llama-3.2-3B")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    save_hardware_info(args.out, args.machine)

    if args.mode == "full" and not torch.cuda.is_available():
        print("[WARN] No CUDA GPU detected. Switching automatically to --mode gguf_only.")
        args.mode = "gguf_only"

    trials_csv = os.path.join(args.out, "energy_trials.csv")
    summary_csv = os.path.join(args.out, "energy_summary_scaled.csv")
    completed = load_completed(trials_csv)
    installed_ollama = get_ollama_installed()

    models = get_models(args.llama_repo)
    if args.models:
        models = [m for m in models if m["short"] in args.models]

    for m in models:
        short_name = m["short"]
        hf_id = m["hf_id"]

        # --- 1. Hugging Face / bitsandbytes (CUDA GPUs only) ---
        if args.mode == "full":
            pending_hf = any(
                (short_name, prec, t) not in completed
                for prec in HF_CONFIGS
                for t in range(1, args.trials + 1)
            )
            if pending_hf:
                tokenizer = AutoTokenizer.from_pretrained(hf_id)
                for prec, quant_config in HF_CONFIGS.items():
                    pending_trials = [t for t in range(1, args.trials + 1) if (short_name, prec, t) not in completed]
                    if not pending_trials:
                        print(f"[SKIP] {short_name} | {prec} (done)")
                        continue

                    print(f"\n{'='*55}\nLoading {short_name} [{prec}] for trials {pending_trials}...\n{'='*55}")
                    load_kwargs = {"device_map": "auto", "dtype": torch.float16}
                    if quant_config is not None:
                        load_kwargs["quantization_config"] = quant_config

                    model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
                    vram_gb = model.get_memory_footprint() / (1024 ** 3)

                    warmup = tokenizer("Hello", return_tensors="pt").to("cuda")
                    with torch.no_grad():
                        _ = model.generate(**warmup, max_new_tokens=10, pad_token_id=tokenizer.eos_token_id)
                    torch.cuda.synchronize()

                    for trial in pending_trials:
                        tracker = EmissionsTracker(
                            project_name=f"{short_name}_{prec}_T{trial}",
                            measure_power_secs=1,
                            output_dir=args.out,
                            log_level="error",
                        )
                        total_tokens = 0
                        tracker.start()
                        start_time = time.time()

                        pbar = tqdm(PROMPTS, desc=f"{short_name} {prec} [T{trial}/{args.trials}]", unit="prompt", colour="green")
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

                        append_trial(trials_csv, {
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
                        time.sleep(args.cooldown)

                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
            else:
                print(f"[SKIP] {short_name} | All HF configs done")

        # --- 2. Ollama / GGUF (Works on GPU or CPU-only laptops) ---
        for prec, candidates in m["gguf"].items():
            pending_trials = [t for t in range(1, args.trials + 1) if (short_name, prec, t) not in completed]
            if not pending_trials:
                print(f"[SKIP] {short_name} | {prec} (done)")
                continue

            ollama_tag, size_gb = resolve_ollama_tag(candidates, installed_ollama)
            if not ollama_tag:
                print(f"[MISSING] {short_name} [{prec}] not found in Ollama. Pull it with:\n  ollama pull {candidates[-1]}")
                continue

            print(f"\n{'='*55}\nLoading {short_name} [{prec}] ({ollama_tag}, {size_gb:.2f} GB) for trials {pending_trials}...\n{'='*55}")
            requests.post(OLLAMA_GEN_URL, json={
                "model": ollama_tag, "prompt": "Hello", "stream": False,
                "options": {"num_predict": 10, "temperature": 0.0}
            }).raise_for_status()

            for trial in pending_trials:
                tracker = EmissionsTracker(
                    project_name=f"{short_name}_{prec}_T{trial}",
                    measure_power_secs=1,
                    output_dir=args.out,
                    log_level="error",
                )
                total_tokens = 0
                tracker.start()
                start_time = time.time()

                pbar = tqdm(PROMPTS, desc=f"{short_name} {prec} [T{trial}/{args.trials}]", unit="prompt", colour="cyan")
                for prompt in pbar:
                    resp = requests.post(OLLAMA_GEN_URL, json={
                        "model": ollama_tag, "prompt": prompt, "stream": False,
                        "options": {"num_predict": 128, "temperature": 0.0}
                    }).json()
                    total_tokens += resp.get("eval_count", 0)
                    pbar.set_postfix(tok_s=f"{total_tokens/(time.time()-start_time):.1f}")

                elapsed = time.time() - start_time
                emissions_kg = tracker.stop()
                energy_j = tracker._total_energy.kWh * 3_600_000

                append_trial(trials_csv, {
                    "Model_Short": short_name,
                    "Precision": prec,
                    "Trial": trial,
                    "VRAM_GB": round(size_gb, 2),
                    "Total_Tokens": total_tokens,
                    "Time_s": round(elapsed, 2),
                    "Throughput_tok_s": round(total_tokens / elapsed, 2),
                    "Energy_Joules": round(energy_j, 2),
                    "Joules_per_Token": round(energy_j / total_tokens, 4),
                    "CO2_g": round(emissions_kg * 1000, 4),
                })
                completed.add((short_name, prec, trial))
                time.sleep(args.cooldown)

            requests.post(OLLAMA_GEN_URL, json={"model": ollama_tag, "keep_alive": 0})
            time.sleep(3)

    if os.path.exists(trials_csv):
        trials_df = pd.read_csv(trials_csv)
        summary = trials_df.groupby(["Model_Short", "Precision"], sort=False).agg(
            VRAM_GB=("VRAM_GB", "mean"),
            Throughput_Mean=("Throughput_tok_s", "mean"),
            Throughput_SD=("Throughput_tok_s", "std"),
            Joules_Mean=("Joules_per_Token", "mean"),
            Joules_SD=("Joules_per_Token", "std"),
            CO2_Mean_g=("CO2_g", "mean"),
            CO2_SD_g=("CO2_g", "std"),
        ).reset_index().round(4)
        summary.to_csv(summary_csv, index=False)
        print("\n=== SCALED ENERGY SUMMARY (Mean ± SD) ===")
        print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
