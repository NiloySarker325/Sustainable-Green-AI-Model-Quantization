import os
import gc
import sys
import glob
import json
import subprocess
import torch
import lm_eval
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LIMIT = 250
BASE_OUT = "results_scaled/eval_250"
os.makedirs(BASE_OUT, exist_ok=True)

MODELS = [
    {
        "short": "qwen25",
        "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "gguf": {"GGUF_Q8_0": "qwen25-3b-q8", "GGUF_Q4_K_M": "qwen25-3b-q4"},
    },
    {
        "short": "phi35",
        "hf_id": "microsoft/Phi-3.5-mini-instruct",
        "gguf": {"GGUF_Q8_0": "phi35-q8", "GGUF_Q4_K_M": "phi35-q4"},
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

def already_done(folder):
    return len(glob.glob(f"{folder}/**/*.json", recursive=True)) > 0

for m in MODELS:
    short = m["short"]
    hf_id = m["hf_id"]
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    # --- 1. Hugging Face Models ---
    for prec, quant_config in HF_CONFIGS.items():
        out_dir = os.path.join(BASE_OUT, short, prec)
        if already_done(out_dir):
            print(f"[SKIP] {short} | {prec} (already evaluated)")
            continue

        print(f"\n{'='*55}\nEvaluating {hf_id} [{prec}] (limit={LIMIT})...\n{'='*55}")
        load_kwargs = {"device_map": "auto", "dtype": torch.float16}
        if quant_config is not None:
            load_kwargs["quantization_config"] = quant_config

        model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
        bs = 1 if (short == "phi35" and prec == "FP16") else 4
        lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=bs)

        results = lm_eval.simple_evaluate(model=lm_obj, tasks=["gsm8k"], limit=LIMIT)

        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(results["results"], f, indent=2)

        del lm_obj, model
        gc.collect()
        torch.cuda.empty_cache()

    # --- 2. Ollama GGUF Models ---
    for prec, ollama_tag in m["gguf"].items():
        out_dir = os.path.join(BASE_OUT, short, prec)
        if already_done(out_dir):
            print(f"[SKIP] {short} | {prec} (already evaluated)")
            continue

        print(f"\n{'='*55}\nEvaluating {ollama_tag} [{prec}] via Ollama (limit={LIMIT})...\n{'='*55}")
        cmd = [
            sys.executable, "-m", "lm_eval",
            "--model", "local-completions",
            "--tasks", "gsm8k",
            "--model_args", f"model={ollama_tag},base_url=http://localhost:11434/v1/completions,tokenizer={hf_id},tokenized_requests=False,num_concurrent=1",
            "--limit", str(LIMIT),
            "--output_path", out_dir,
        ]
        subprocess.run(cmd, check=True)

print("\nAll 10 scaled GSM8K evaluations (limit=250) are complete!")