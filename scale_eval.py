import os
import gc
import sys
import glob
import json
import argparse
import requests
import subprocess
import torch
import lm_eval
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"

def get_models(llama_repo):
    return [
        {
            "short": "smollm2",
            "label": "SmolLM2-1.7B",
            "hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "gguf": {
                "GGUF_Q8_0": ["smollm2-q8", "hf.co/bartowski/SmolLM2-1.7B-Instruct-GGUF:Q8_0"],
                "GGUF_Q4_K_M": ["smollm2-q4", "hf.co/bartowski/SmolLM2-1.7B-Instruct-GGUF:Q4_K_M"],
            },
        },
        {
            "short": "qwen25",
            "label": "Qwen2.5-3B",
            "hf_id": "Qwen/Qwen2.5-3B-Instruct",
            "gguf": {
                "GGUF_Q8_0": ["qwen25-3b-q8", "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q8_0"],
                "GGUF_Q4_K_M": ["qwen25-3b-q4", "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"],
            },
        },
        {
            "short": "llama32",
            "label": "Llama-3.2-3B",
            "hf_id": llama_repo,
            "gguf": {
                "GGUF_Q8_0": ["llama32-3b-q8", "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q8_0"],
                "GGUF_Q4_K_M": ["llama32-3b-q4", "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"],
            },
        },
        {
            "short": "phi35",
            "label": "Phi-3.5-mini",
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

def already_done(folder):
    return len(glob.glob(f"{folder}/**/*.json", recursive=True)) > 0

def get_ollama_installed():
    resp = requests.get(OLLAMA_TAGS_URL, timeout=10)
    resp.raise_for_status()
    return {m["name"] for m in resp.json().get("models", [])}

def resolve_ollama_tag(candidates, installed_set):
    for tag in candidates:
        for exact in (tag, f"{tag}:latest"):
            if exact in installed_set:
                return exact
    return None

def main():
    parser = argparse.ArgumentParser(description="Portable 4-model GSM8K evaluation runner")
    parser.add_argument("--out", default="results_scaled/eval_250", help="Output base folder")
    parser.add_argument("--limit", type=int, default=250, help="Number of GSM8K questions (default: 250)")
    parser.add_argument("--mode", choices=["full", "gguf_only"], default="full", help="full (HF+GGUF) or gguf_only")
    parser.add_argument("--models", nargs="+", default=None, help="Optional subset: smollm2 qwen25 llama32 phi35")
    parser.add_argument("--llama-repo", default="meta-llama/Llama-3.2-3B-Instruct", help="HF repo for Llama-3.2-3B")
    args = parser.parse_args()

    if args.mode == "full" and not torch.cuda.is_available():
        print("[WARN] No CUDA GPU detected. Switching automatically to --mode gguf_only.")
        args.mode = "gguf_only"

    os.makedirs(args.out, exist_ok=True)
    installed_ollama = get_ollama_installed()

    models = get_models(args.llama_repo)
    if args.models:
        models = [m for m in models if m["short"] in args.models]

    for m in models:
        short = m["short"]
        hf_id = m["hf_id"]

        # --- 1. Hugging Face Models ---
        if args.mode == "full":
            pending_hf = [p for p in HF_CONFIGS if not already_done(os.path.join(args.out, short, p))]
            if pending_hf:
                tokenizer = AutoTokenizer.from_pretrained(hf_id)
                for prec in pending_hf:
                    out_dir = os.path.join(args.out, short, prec)
                    quant_config = HF_CONFIGS[prec]
                    print(f"\n{'='*55}\nEvaluating {hf_id} [{prec}] (limit={args.limit})...\n{'='*55}")
                    load_kwargs = {"device_map": "auto", "dtype": torch.float16}
                    if quant_config is not None:
                        load_kwargs["quantization_config"] = quant_config

                    model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
                    bs = 1 if (short in ("phi35", "llama32") and prec == "FP16") else 4
                    lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=bs)

                    results = lm_eval.simple_evaluate(model=lm_obj, tasks=["gsm8k"], limit=args.limit)

                    os.makedirs(out_dir, exist_ok=True)
                    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
                        json.dump(results["results"], f, indent=2)

                    del lm_obj, model
                    gc.collect()
                    torch.cuda.empty_cache()
            else:
                print(f"[SKIP] {short} | All HF evals done")

        # --- 2. Ollama GGUF Models ---
        for prec, candidates in m["gguf"].items():
            out_dir = os.path.join(args.out, short, prec)
            if already_done(out_dir):
                print(f"[SKIP] {short} | {prec} (already evaluated)")
                continue

            ollama_tag = resolve_ollama_tag(candidates, installed_ollama)
            if not ollama_tag:
                print(f"[MISSING] {short} [{prec}] not found in Ollama. Pull it with:\n  ollama pull {candidates[-1]}")
                continue

            print(f"\n{'='*55}\nEvaluating {ollama_tag} [{prec}] via Ollama (limit={args.limit})...\n{'='*55}")
            cmd = [
                sys.executable, "-m", "lm_eval",
                "--model", "local-completions",
                "--tasks", "gsm8k",
                "--model_args", f"model={ollama_tag},base_url=http://127.0.0.1:11434/v1/completions,tokenizer={hf_id},tokenized_requests=False,num_concurrent=1",
                "--limit", str(args.limit),
                "--output_path", out_dir,
            ]
            subprocess.run(cmd, check=True)

    print(f"\nAll requested GSM8K evaluations (limit={args.limit}) are complete!")

if __name__ == "__main__":
    main()
