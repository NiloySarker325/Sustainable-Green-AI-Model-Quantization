# Energy–Accuracy Trade-Off Analysis of Quantized Open-Source LLMs on Resource-Constrained Hardware

Empirical systems benchmark measuring per-token inference energy (**J/token**), decoding throughput (**tok/s**), VRAM footprint, component power decomposition (**GPU / CPU / RAM**), and multi-step mathematical reasoning accuracy (**GSM8K**, $n = 250$) across **4 compact open-weight LLM families**, **5 precision/runtime configurations**, and **4 heterogeneous consumer laptops** (**204 energy trials total**).

---

## Key Findings

1. **Runtime engine dominates bitwidth:** At identical 8-bit precision on an RTX 4070 Laptop GPU (8 GB VRAM), PyTorch + `bitsandbytes` 8-bit *increases* energy per token by **+57.2% to +114.6%** over FP16 on VRAM-resident models due to dequantization/kernel stalls that collapse throughput while fixed CPU + RAM power keeps burning. Switching to compiled C++ `GGUF_Q8_0` (Ollama / `llama.cpp`) cuts energy by **-62.5% to -85.4%** (`3.7x–14.6x` faster) at the exact same 8-bit width.
2. **8 GB VRAM spillover cliff replicated across 3 GPUs:** `Phi-3.5-mini` FP16 (`7.12 GB` weights) overflows 8 GB VRAM into host RAM, collapsing throughput to `3.45–4.17 tok/s` and spiking energy to `16.34–29.13 J/tok`. Quantizing to `GGUF_Q4_K_M` eliminates **-86.8% to -93.4%** of energy cost (`1.47 J/tok` on RTX 4070; `1.91 J/tok` on Quadro RTX 4000).
3. **Quantized larger models strictly dominate unquantized smaller models:** On the ASUS TUF F15, `Phi-3.5-mini GGUF_Q4_K_M` (`1.47 J/tok`, `84.9 tok/s`, `73.2%` GSM8K) outperforms `SmolLM2-1.7B FP16` (`3.31 J/tok`, `25.1 tok/s`, `44.8%` GSM8K) by **+28.4 percentage points** while using **55.7% less energy** at **3.38x higher speed**.
4. **Ada Lovelace vs. Turing (Bandwidth vs. Efficiency):** On GGUF inference, the older 12 nm Turing Quadro RTX 4000 (256-bit GDDR6 bus, ~168 W total) decodes **1.04x–1.33x faster** than the 4 nm Ada RTX 4070 (128-bit bus, ~116 W total), yet the RTX 4070 uses **10.1%–24.0% less energy per token** across every GGUF config (**-31.3%** average across all 20 configs).
5. **15 W CPU-only ultrabook vs. unoptimized GPU stacks:** Running `GGUF_Q4_K_M` on a CPU-only Intel Core Ultra 5 235U (`1.72–2.90 J/tok`) uses **48.0%–86.3% less energy per token** than an RTX 4070 running PyTorch `FP16`.

---

## Hardware Testbed (4 Machines, 204 Trials)

| Machine ID | Laptop Model | CPU | GPU (VRAM) | RAM | Mode & Scope | Status |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| `rtx4070` | **ASUS TUF Gaming F15** | Intel Core i7-13620H | NVIDIA RTX 4070 Laptop (8 GB, Ada) | 32 GB DDR5 | Full 20 configs (60 trials) + GSM8K ($n=250$) | Locked |
| `dell_7740` | **Dell Precision 7740** | Intel Core i7-9750H | NVIDIA Quadro RTX 4000 (8 GB, Turing) | 32 GB DDR4 | Full 20 configs (60 trials) | Locked |
| `dell_cpu` | **Dell Pro 16** | Intel Core Ultra 5 235U | None (CPU-only, 15 W PL1) | 16 GB | 8 GGUF configs (24 trials) | Locked |
| `peer_gpu` | **ASUS ROG Zephyrus M16** | Intel Core i9-13900H | NVIDIA RTX 4070 Laptop (8 GB, Ada) | 16 GB DDR5 | Full 20 configs (60 trials) | Updating (`127.0.0.1` + SmolLM2 fix) |

---

## Primary Results — ASUS TUF Gaming F15 (RTX 4070, 8 GB VRAM)

All 60 energy trials span `2,212–2,560` generated tokens (3 trials per config, median CV `1.44%`, `18/20` configs `< 3%` CV). Carbon projections use `256` tokens/query across `1B` queries at the U.S. national average grid intensity (`0.341 tCO₂e/MWh`).

| Model Family | Precision / Runtime | VRAM (GB) | Speed (tok/s) | Energy (J/tok ± SD) | Δ vs. FP16 | GSM8K Flex (%) | 1B-Query $\text{tCO}_2\text{e}$ | Pareto? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SmolLM2-1.7B** | `FP16` (HF) | 3.19 | 25.12 ± 0.19 | 3.31 ± 0.02 | Baseline | 44.8 | 80.2 t | — |
| **SmolLM2-1.7B** | `8-bit` (bnb) | 1.69 | 7.40 ± 0.15 | 6.89 ± 0.18 | +108.5% | 44.0 | 167.2 t | — |
| **SmolLM2-1.7B** | `4-bit_NF4` (bnb) | 0.94 | 19.16 ± 0.67 | 2.82 ± 0.07 | -14.6% | 42.4 | 68.5 t | — |
| **SmolLM2-1.7B** | `GGUF_Q8_0` (Ollama) | 1.70 | 108.27 ± 0.59 | 1.01 ± 0.01 | -69.5% | 47.2 | 24.4 t | **Yes** |
| **SmolLM2-1.7B** | `GGUF_Q4_K_M` (Ollama) | 0.98 | **159.50 ± 1.76** | **0.72 ± 0.01** | **-78.1%** | 43.2 | **17.5 t** | **Yes** |
| **Qwen2.5-3B** | `FP16` (HF) | 5.75 | 23.46 ± 0.56 | 4.98 ± 0.03 | Baseline | 65.6 | 120.7 t | — |
| **Qwen2.5-3B** | `8-bit` (bnb) | 3.16 | 6.56 ± 0.04 | 10.69 ± 0.17 | +114.6% | 63.2 | 259.1 t | — |
| **Qwen2.5-3B** | `4-bit_NF4` (bnb) | 1.87 | 19.17 ± 0.05 | 4.10 ± 0.02 | -17.6% | 65.6 | 99.5 t | — |
| **Qwen2.5-3B** | `GGUF_Q8_0` (Ollama) | 3.37 | 63.52 ± 0.91 | 1.81 ± 0.05 | -63.7% | 63.2 | 43.9 t | — |
| **Qwen2.5-3B** | `GGUF_Q4_K_M` (Ollama) | 1.96 | 99.02 ± 1.11 | 1.22 ± 0.01 | **-75.6%** | 61.6 | 29.5 t | **Yes** |
| **Llama-3.2-3B** | `FP16` (HF) | 5.98 | 14.14 ± 0.98 | 6.09 ± 0.32 | Baseline | 70.0 | 147.7 t | — |
| **Llama-3.2-3B** | `8-bit` (bnb) | 3.36 | 5.42 ± 0.14 | 9.57 ± 0.14 | +57.2% | 64.8 | 232.1 t | — |
| **Llama-3.2-3B** | `4-bit_NF4` (bnb) | 2.05 | 11.48 ± 0.33 | 4.70 ± 0.09 | -22.9% | 63.6 | 113.9 t | — |
| **Llama-3.2-3B** | `GGUF_Q8_0` (Ollama) | 3.19 | 60.84 ± 2.11 | 1.87 ± 0.06 | -69.4% | 69.2 | 45.2 t | — |
| **Llama-3.2-3B** | `GGUF_Q4_K_M` (Ollama) | 1.88 | 96.42 ± 0.87 | 1.27 ± 0.01 | **-79.1%** | 57.6 | 30.8 t | — |
| **Phi-3.5-mini** | `FP16` (HF, *VRAM cliff*) | 7.12 | 4.17 ± 0.54 | 21.21 ± 1.55 | Baseline | **82.4** | 514.4 t | **Yes** |
| **Phi-3.5-mini** | `8-bit` (bnb) | 3.74 | 14.72 ± 0.08 | 5.64 ± 0.02 | -73.4% | 78.0 | 136.9 t | **Yes** |
| **Phi-3.5-mini** | `4-bit_NF4` (bnb) | 2.05 | 29.58 ± 0.06 | 3.49 ± 0.00 | -83.5% | 77.6 | 84.7 t | **Yes** |
| **Phi-3.5-mini** | `GGUF_Q8_0` (Ollama) | 3.78 | 54.62 ± 0.49 | 2.11 ± 0.01 | -90.0% | 74.8 | 51.3 t | **Yes** |
| **Phi-3.5-mini** | `GGUF_Q4_K_M` (Ollama) | 2.23 | 84.91 ± 0.35 | 1.47 ± 0.003 | **-93.1%** | 73.2 | 35.5 t | **Yes** |

---

## Repository Structure

```text
├── scale_energy.py             # Main energy & throughput benchmark runner (HF + Ollama GGUF)
├── scale_eval.py               # Deterministic GSM8K (n=250) accuracy evaluator via lm-eval
├── fix_smollm2_hf_energy.py    # Chat-template patch for SmolLM2-1.7B HF energy trials
├── fix_smollm2_hf_eval.py      # Chat-template patch for SmolLM2-1.7B HF GSM8K evaluation
├── analyze_scaled.py           # Merges telemetry + GSM8K scores, Pareto & carbon analysis
├── generate_paper_figures.py   # Generates publication-ready charts
├── Modelfile.*                 # Custom Ollama Modelfiles for local GGUF configurations
├── requirements.txt            # Python dependencies
├── results_scaled/             # Primary ASUS TUF F15 dataset (energy, emissions, eval_250, figures)
├── results_machines/           # Cross-hardware datasets (dell_7740/, dell_cpu/, peer_gpu/)
└── legacy_phase1/              # Archived 2-model preliminary scripts & data
Reproduction Guide
1. Environment Setup (Windows / Linux)
PowerShell
git clone [https://github.com/NiloySarker325/Sustainable-Green-AI-Model-Quantization.git](https://github.com/NiloySarker325/Sustainable-Green-AI-Model-Quantization.git)
cd Sustainable-Green-AI-Model-Quantization

python -m venv green_ai_env
.\green_ai_env\Scripts\Activate.ps1

# Install PyTorch matching your CUDA driver (e.g., cu124 or cu130; use /whl/cpu for CPU-only)
pip install torch --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install -r requirements.txt
2. Pull GGUF Models into Ollama
PowerShell
ollama pull hf.co/bartowski/SmolLM2-1.7B-Instruct-GGUF:Q8_0
ollama pull hf.co/bartowski/SmolLM2-1.7B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q8_0
ollama pull hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q8_0
ollama pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/bartowski/Phi-3.5-mini-instruct-GGUF:Q8_0
ollama pull hf.co/bartowski/Phi-3.5-mini-instruct-GGUF:Q4_K_M
3. Run Energy Telemetry Benchmarks
Keep the machine plugged into AC power on Best Performance mode.

Important Windows Notes:

Always query Ollama via http://127.0.0.1:11434 (with NO_PROXY="127.0.0.1,localhost") rather than localhost:11434 to avoid Windows' ~2 s/prompt IPv6 (::1) refusal timeout.

On transformers >= 5.x on Windows, set HF_DEACTIVATE_ASYNC_LOAD=1 and USE_HUB_KERNELS=0 before running Hugging Face models to avoid native safetensors async-load access violations and triton import errors.

PowerShell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:HF_DEACTIVATE_ASYNC_LOAD = "1"
$env:USE_HUB_KERNELS = "0"

# GGUF-only sweep (CPU-only or quick cross-hardware run)
python -u scale_energy.py --out results_machines/<machine_id> --machine <machine_id> --mode gguf_only

# Full 20-config GPU sweep (HF FP16/8-bit/4-bit + GGUF Q8_0/Q4_K_M)
python -u scale_energy.py --out results_machines/<machine_id> --machine <machine_id> --mode full --llama-repo unsloth/Llama-3.2-3B-Instruct

# Patch SmolLM2-1.7B HF trials with chat template so all 60 trials generate ~2,200+ tokens
python -u fix_smollm2_hf_energy.py --out results_machines/<machine_id>
4. Run Accuracy Evaluation & Analysis
GSM8K accuracy is deterministic (do_sample=False, temperature 0.0) and only needs to be run once on a single CUDA machine:

PowerShell
python scale_eval.py
python analyze_scaled.py
License
This project is licensed under the terms in LICENSE.txt.