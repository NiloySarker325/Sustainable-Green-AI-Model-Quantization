import os
import gc
import time
import shutil
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from codecarbon import EmissionsTracker

OUT_DIR = "results_scaled"
TRIALS_CSV = os.path.join(OUT_DIR, "energy_trials.csv")
SUMMARY_CSV = os.path.join(OUT_DIR, "energy_summary_scaled.csv")
BACKUP_CSV = os.path.join(OUT_DIR, "energy_trials_backup_before_smollm2_fix.csv")

SHORT_NAME = "SmolLM2-1.7B"
HF_ID = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
TRIALS = 3
COOLDOWN = 15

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

MODEL_ORDER = ["SmolLM2-1.7B", "Qwen2.5-3B", "Llama-3.2-3B", "Phi-3.5-mini"]
PREC_ORDER = ["FP16", "8-bit", "4-bit_NF4", "GGUF_Q8_0", "GGUF_Q4_K_M"]


def append_trial(row):
    df = pd.DataFrame([row])
    df.to_csv(TRIALS_CSV, mode="a", header=not os.path.exists(TRIALS_CSV), index=False)


def main():
    if not os.path.exists(TRIALS_CSV):
        raise FileNotFoundError(f"Could not find {TRIALS_CSV}")

    # One-time safety backup before removing the short-sequence SmolLM2 HF rows
    if not os.path.exists(BACKUP_CSV):
        shutil.copyfile(TRIALS_CSV, BACKUP_CSV)
        print(f"[INFO] Backed up original trials to {BACKUP_CSV}")

    # Idempotently drop only the truncated SmolLM2-1.7B HF rows (< 1,000 tokens)
    df = pd.read_csv(TRIALS_CSV)
    is_short_smol_hf = (
        (df["Model_Short"] == SHORT_NAME)
        & (df["Precision"].isin(HF_CONFIGS.keys()))
        & (df["Total_Tokens"] < 1000)
    )
    if is_short_smol_hf.any():
        removed = int(is_short_smol_hf.sum())
        df = df[~is_short_smol_hf].copy()
        df.to_csv(TRIALS_CSV, index=False)
        print(f"[INFO] Removed {removed} truncated {SHORT_NAME} HF rows; {len(df)} rows kept.")

    completed = set(zip(df["Model_Short"], df["Precision"], df["Trial"]))
    tokenizer = AutoTokenizer.from_pretrained(HF_ID)

    # Pre-format prompts with SmolLM2's chat template
    formatted_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in PROMPTS
    ]
    warmup_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        add_generation_prompt=True,
    )

    for prec, quant_config in HF_CONFIGS.items():
        pending_trials = [t for t in range(1, TRIALS + 1) if (SHORT_NAME, prec, t) not in completed]
        if not pending_trials:
            print(f"[SKIP] {SHORT_NAME} | {prec} (already re-run)")
            continue

        print(f"\n{'='*55}\nLoading {SHORT_NAME} [{prec}] with chat template for trials {pending_trials}...\n{'='*55}")
        load_kwargs = {"device_map": "auto", "dtype": torch.float16}
        if quant_config is not None:
            load_kwargs["quantization_config"] = quant_config

        model = AutoModelForCausalLM.from_pretrained(HF_ID, **load_kwargs)
        vram_gb = model.get_memory_footprint() / (1024 ** 3)

        warmup = tokenizer(warmup_text, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            _ = model.generate(**warmup, max_new_tokens=10, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()

        for trial in pending_trials:
            tracker = EmissionsTracker(
                project_name=f"{SHORT_NAME}_{prec}_T{trial}",
                measure_power_secs=1,
                output_dir=OUT_DIR,
                log_level="error",
            )
            total_tokens = 0
            tracker.start()
            start_time = time.time()

            pbar = tqdm(formatted_prompts, desc=f"{SHORT_NAME} {prec} [T{trial}/{TRIALS}]", unit="prompt", colour="green")
            for prompt_txt in pbar:
                inputs = tokenizer(prompt_txt, return_tensors="pt", add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=128,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                total_tokens += outputs.shape[1] - inputs["input_ids"].shape[1]
                pbar.set_postfix(tok_s=f"{total_tokens / (time.time() - start_time):.1f}", toks=total_tokens)

            torch.cuda.synchronize()
            elapsed = time.time() - start_time
            emissions_kg = tracker.stop()
            energy_j = tracker._total_energy.kWh * 3_600_000

            append_trial({
                "Model_Short": SHORT_NAME,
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
            completed.add((SHORT_NAME, prec, trial))
            time.sleep(COOLDOWN)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Rebuild cleanly sorted energy_summary_scaled.csv
    trials_df = pd.read_csv(TRIALS_CSV)
    trials_df["Model_Short"] = pd.Categorical(trials_df["Model_Short"], categories=MODEL_ORDER, ordered=True)
    trials_df["Precision"] = pd.Categorical(trials_df["Precision"], categories=PREC_ORDER, ordered=True)
    trials_df = trials_df.sort_values(["Model_Short", "Precision", "Trial"])

    summary = trials_df.groupby(["Model_Short", "Precision"], observed=True).agg(
        VRAM_GB=("VRAM_GB", "mean"),
        Throughput_Mean=("Throughput_tok_s", "mean"),
        Throughput_SD=("Throughput_tok_s", "std"),
        Joules_Mean=("Joules_per_Token", "mean"),
        Joules_SD=("Joules_per_Token", "std"),
        CO2_Mean_g=("CO2_g", "mean"),
        CO2_SD_g=("CO2_g", "std"),
    ).reset_index().round(4)
    summary.to_csv(SUMMARY_CSV, index=False)

    print("\n=== UPDATED SmolLM2-1.7B TOKEN COUNTS & ENERGY ===")
    smol_check = trials_df[trials_df["Model_Short"] == SHORT_NAME].groupby("Precision", observed=True).agg(
        Tokens_Mean=("Total_Tokens", "mean"),
        Throughput_Mean=("Throughput_tok_s", "mean"),
        Joules_Mean=("Joules_per_Token", "mean"),
        Joules_SD=("Joules_per_Token", "std"),
        CO2_Mean_g=("CO2_g", "mean"),
    ).round(4)
    print(smol_check.to_string())


if __name__ == "__main__":
    main()