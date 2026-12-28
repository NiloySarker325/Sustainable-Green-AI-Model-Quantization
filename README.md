# Energy–Accuracy Trade-Off Analysis of Quantized Open-Source LLMs on Resource-Constrained Hardware

Empirical systems benchmark measuring per-token inference energy (**J/token**), decoding throughput (**tok/s**), VRAM footprint, component power decomposition (**GPU / CPU / RAM**), and multi-step mathematical reasoning accuracy (**GSM8K**, $n = 250$ across all 20 setups plus full-test-set validation at $n = 1{,}319$ on the 12 core 3B and 3.8B setups) across **4 compact open-weight LLM families**, **5 precision/runtime configurations**, and **4 heterogeneous consumer laptops** (**204 locked energy trials total**).

---

## Key Findings

1. **Runtime engine dominates bitwidth (and holds on GPU-only sensor energy):** On VRAM-resident models across all three 8 GB GPUs, PyTorch + `bitsandbytes` 8-bit *increases* total energy per token by **+20.3% to +195.0%** over FP16 (`+57.2%` to `+129.6%` on the TUF F15; `+20.3%` to `+93.0%` on the Zephyrus M16; `+85.6%` to `+195.0%` on the Precision 7740) largely because slow decoding keeps host CPU and RAM powered longer. Switching to compiled C++ `GGUF` (Ollama / `llama.cpp`) at the exact same bit-width cuts total energy by **-50.2% to -91.8%**—and beats `bitsandbytes` in **all 24/24 comparisons** even when counting **NVML GPU energy alone** (`-29.6%` to `-84.9%` at 8-bit; `-19.7%` to `-73.2%` at 4-bit).
2. **8 GB VRAM spillover cliff replicated across 3 GPUs:** `Phi-3.5-mini` FP16 (`7.12 GB` weights) overflows 8 GB VRAM into host RAM, collapsing throughput (`3.42 tok/s` on TUF F15) and spiking energy to `16.34–29.13 J/tok` across the three GPUs. Quantizing to `GGUF_Q4_K_M` eliminates **-91.3% to -93.4%** of energy cost (`1.42 J/tok` on Zephyrus M16; `1.47 J/tok` on TUF F15; `1.91 J/tok` on Quadro RTX 4000).
3. **Quantized larger models strictly dominate unquantized smaller models (confirmed at $n = 1{,}319$):** On the full GSM8K test set, `Phi-3.5-mini GGUF_Q4_K_M` (`1.47 J/tok`, `84.9 tok/s`, **`74.45% ± 1.20%`**) outperforms every smaller FP16 model on energy, speed, and statistically significant accuracy simultaneously: **+10.84 pp** over `Qwen2.5-3B FP16` (`63.61%`, `-77.1%` energy, `7.91x` faster), **+6.82 pp** over `Llama-3.2-3B FP16` (`67.63%`, `-75.9%` energy, `6.00x` faster), and **+29.65 pp** over `SmolLM2-1.7B FP16` (`44.8%` at $n=250$, `-55.7%` energy, `3.38x` faster).
4. **Ada Lovelace vs. Turing (Bandwidth vs. Efficiency):** On GGUF inference, the older 12 nm Turing Quadro RTX 4000 (256-bit GDDR6 bus, ~168.5 W total) decodes **1.04x–1.33x faster** than the 4 nm Ada RTX 4070 (128-bit bus, ~116.9 W total), yet the RTX 4070 uses **10.1%–24.0% less energy per token** across every GGUF config (**-28.0%** average across all 20 configs).
5. **Cross-chassis RTX 4070 convergence & 3-GPU rank invariance:** Across two distinct RTX 4070 laptops (ASUS TUF F15 with 32 GB RAM vs. ASUS ROG Zephyrus M16 with 16 GB RAM), GGUF energy per token converges within **3.81% mean absolute difference** (`0.72–2.11` vs. `0.73–2.01 J/tok`). Across all 20 locked configurations on all three 8 GB GPUs, energy rankings remain strongly invariant (Spearman $\rho = 0.970\text{–}0.991$, Pearson $r = 0.970\text{–}0.991$).
6. **15 W CPU-only ultrabook vs. unoptimized GPU stacks:** Running `GGUF_Q4_K_M` on a CPU-only Intel Core Ultra 5 235U (`1.72–2.90 J/tok`) uses **48.0%–86.0% less energy per token** than an RTX 4070 running PyTorch `FP16`, while GPU GGUF inference beats the 15 W CPU by **-38.5% to -51.4%** via race-to-idle.

---

## Hardware Testbed (4 Machines, 204 Locked Trials)

| Machine ID | Laptop Model | CPU | GPU (Arch., Bus, VRAM) | RAM | Mode & Scope | Status |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| `rtx4070` | **ASUS TUF Gaming F15** | Intel Core i7-13620H | NVIDIA RTX 4070 Laptop (Ada, 128-bit, 8 GB) | 32 GB DDR5 | Full 20 configs (60 trials) + GSM8K ($n=250$ & $n=1{,}319$) | **Locked** |
| `peer_gpu` | **ASUS ROG Zephyrus M16** | Intel Core i9-13900H | NVIDIA RTX 4070 Laptop (Ada, 128-bit, 8 GB) | 16 GB DDR5 | Full 20 configs (60 trials) | **Locked** |
| `dell_7740` | **Dell Precision 7740** | Intel Core i7-9750H | NVIDIA Quadro RTX 4000 (Turing, 256-bit, 8 GB) | 32 GB DDR4 | Full 20 configs (60 trials) | **Locked** |
| `dell_cpu` | **Dell Pro 16** | Intel Core Ultra 5 235U | None (CPU-only, 15 W PL1) | 16 GB | 8 GGUF configs (24 trials) | **Locked** |

---

## Primary Results — ASUS TUF Gaming F15 (RTX 4070, 8 GB VRAM)

All 60 energy trials span `2,212–2,560` generated tokens on a unified December 2026 software stack (`transformers 5.23.0`, `torch 2.6.0+cu124`, `accelerate 1.16.0`, `bitsandbytes 0.50.2`; 3 trials per config, median CV `1.44%`, `18/20` configs `<= 3%` CV). Production-scale carbon projections use `256` tokens/query across `1B` queries with hyperscale **`PUE = 1.20`** and U.S. national average grid intensity (`0.341 kg CO₂e/kWh`).

| Model Family | Precision / Runtime | VRAM (GB) | Speed (tok/s) | Energy (J/tok ± SD) | Δ vs. FP16 | GSM8K Flex ($n=250$) | 1B-Query $\text{tCO}_2\text{e}$ (PUE 1.20) | Pareto? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SmolLM2-1.7B** | `FP16` (HF) | 3.19 | 25.12 ± 0.19 | 3.31 ± 0.02 | Baseline | 44.8% | 96.2 t | — |
| **SmolLM2-1.7B** | `8-bit` (bnb) | 1.69 | 7.40 ± 0.15 | 6.89 ± 0.18 | +108.5% | 44.0% | 200.6 t | — |
| **SmolLM2-1.7B** | `4-bit_NF4` (bnb) | 0.94 | 19.16 ± 0.67 | 2.82 ± 0.07 | -14.6% | 42.4% | 82.1 t | — |
| **SmolLM2-1.7B** | `GGUF_Q8_0` (Ollama) | 1.70 | 108.27 ± 0.59 | 1.01 ± 0.01 | -69.5% | 47.2% | 29.3 t | **Yes** |
| **SmolLM2-1.7B** | `GGUF_Q4_K_M` (Ollama) | 0.98 | **159.50 ± 1.76** | **0.72 ± 0.01** | **-78.1%** | 43.2% | **21.0 t** | **Yes** |
| **Qwen2.5-3B** | `FP16` (HF) | 5.75 | 10.73 ± 0.21 | 6.40 ± 0.17 | Baseline | 65.6% | 186.3 t | — |
| **Qwen2.5-3B** | `8-bit` (bnb) | 3.16 | 3.41 ± 0.01 | 14.70 ± 0.01 | +129.6% | 63.2% | 427.7 t | — |
| **Qwen2.5-3B** | `4-bit_NF4` (bnb) | 1.87 | 9.05 ± 0.36 | 5.80 ± 0.24 | -9.4% | 65.6% | 168.7 t | — |
| **Qwen2.5-3B** | `GGUF_Q8_0` (Ollama) | 3.37 | 63.52 ± 0.91 | 1.81 ± 0.05 | -71.7% | 63.2% | 52.6 t | — |
| **Qwen2.5-3B** | `GGUF_Q4_K_M` (Ollama) | 1.96 | **99.02 ± 1.11** | **1.22 ± 0.01** | **-81.0%** | 61.6% | **35.4 t** | **Yes** |
| **Llama-3.2-3B** | `FP16` (HF) | 5.98 | 14.14 ± 0.98 | 6.09 ± 0.32 | Baseline | 70.0% | 177.2 t | — |
| **Llama-3.2-3B** | `8-bit` (bnb) | 3.36 | 5.42 ± 0.14 | 9.57 ± 0.14 | +57.2% | 64.8% | 278.5 t | — |
| **Llama-3.2-3B** | `4-bit_NF4` (bnb) | 2.05 | 11.48 ± 0.33 | 4.70 ± 0.09 | -22.9% | 63.6% | 136.7 t | — |
| **Llama-3.2-3B** | `GGUF_Q8_0` (Ollama) | 3.19 | 60.84 ± 2.11 | 1.87 ± 0.06 | -69.4% | 69.2% | 54.3 t | — |
| **Llama-3.2-3B** | `GGUF_Q4_K_M` (Ollama) | 1.88 | **96.42 ± 0.87** | **1.27 ± 0.01** | **-79.1%** | 57.6% | **37.0 t** | — |
| **Phi-3.5-mini** | `FP16` (HF, *VRAM cliff*) | 7.12 | 3.42 ± 0.02 | 20.69 ± 0.14 | Baseline | **82.4%** | 602.1 t | **Yes** |
| **Phi-3.5-mini** | `8-bit` (bnb) | 3.74 | 7.37 ± 0.04 | 7.10 ± 0.01 | -65.7% | 78.0% | 206.6 t | **Yes** |
| **Phi-3.5-mini** | `4-bit_NF4` (bnb) | 2.05 | 14.69 ± 0.10 | 3.74 ± 0.03 | -81.9% | 77.6% | 108.9 t | **Yes** |
| **Phi-3.5-mini** | `GGUF_Q8_0` (Ollama) | 3.78 | 54.62 ± 0.49 | 2.11 ± 0.01 | -89.8% | 74.8% | 61.5 t | **Yes** |
| **Phi-3.5-mini** | `GGUF_Q4_K_M` (Ollama) | 2.23 | **84.91 ± 0.35** | **1.47 ± 0.003** | **-92.9%** | 73.2% | **42.6 t** | **Yes** |

---

## Full-Test-Set GSM8K Validation ($n = 1{,}319$, `results_scaled/eval_full/`)

Evaluating the 12 core 3B and 3.8B configurations on all `1,319` GSM8K test questions halves the binomial standard error (`1.20%–1.37%`) and confirms significant accuracy leads for quantized `Phi-3.5-mini` over both 3B FP16 baselines.

| Model Family | Precision / Runtime | $n = 250$ (%) | $n = 1{,}319$ (%) | Correct / 1,319 | Δ vs. FP16 (pp, 95% CI) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Qwen2.5-3B** | `FP16` (HF) | 65.6 ± 3.01 | **63.61 ± 1.33** | 839 | Baseline |
| **Qwen2.5-3B** | `8-bit` (bnb) | 63.2 ± 3.06 | 63.23 ± 1.33 | 834 | -0.38 (`[-4.05, +3.29]`) |
| **Qwen2.5-3B** | `4-bit_NF4` (bnb) | 65.6 ± 3.01 | 61.41 ± 1.34 | 810 | -2.20 (`[-5.88, +1.49]`) |
| **Qwen2.5-3B** | `GGUF_Q8_0` (Ollama) | 63.2 ± 3.06 | 63.46 ± 1.33 | 837 | -0.15 (`[-3.82, +3.52]`) |
| **Qwen2.5-3B** | `GGUF_Q4_K_M` (Ollama) | 61.6 ± 3.08 | 60.20 ± 1.35 | 794 | -3.41 (`[-7.10, +0.29]`) |
| **Llama-3.2-3B** | `FP16` (HF) | 70.0 ± 2.90 | **67.63 ± 1.29** | 892 | Baseline |
| **Llama-3.2-3B** | `8-bit` (bnb) | 64.8 ± 3.03 | 67.25 ± 1.29 | 887 | -0.38 (`[-3.95, +3.19]`) |
| **Llama-3.2-3B** | `4-bit_NF4` (bnb) | 63.6 ± 3.05 | 63.91 ± 1.32 | 843 | **-3.71** (`[-7.32, -0.09]`) |
| **Llama-3.2-3B** | `GGUF_Q8_0` (Ollama) | 69.2 ± 2.93 | 67.10 ± 1.29 | 885 | -0.53 (`[-4.10, +3.04]`) |
| **Llama-3.2-3B** | `GGUF_Q4_K_M` (Ollama) | 57.6 ± 3.13 | 56.48 ± 1.37 | 745 | **-11.14** (`[-14.80, -7.45]`) |
| **Phi-3.5-mini** | `GGUF_Q8_0` (Ollama) | 74.8 ± 2.75 | 73.84 ± 1.21 | 974 | **+10.24** vs. Qwen FP16; **+6.22** vs. Llama FP16 |
| **Phi-3.5-mini** | `GGUF_Q4_K_M` (Ollama) | 73.2 ± 2.81 | **74.45 ± 1.20** | 982 | **+10.84** vs. Qwen FP16; **+6.82** vs. Llama FP16 |

---

## 4-Machine Locked GGUF Comparison (Energy per Token, J/tok)

| Model Family | Precision | ROG Zephyrus M16 (RTX 4070) | TUF Gaming F15 (RTX 4070) | Precision 7740 (Quadro RTX 4000) | Dell Pro 16 (Core Ultra 5 CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SmolLM2-1.7B** | `GGUF_Q8_0` | **0.99** | 1.01 | 1.19 | 2.18 |
| **SmolLM2-1.7B** | `GGUF_Q4_K_M` | 0.73 | **0.72** | 0.92 | 1.72 |
| **Qwen2.5-3B** | `GGUF_Q8_0` | **1.77** | 1.81 | 2.06 | 3.76 |
| **Qwen2.5-3B** | `GGUF_Q4_K_M` | **1.18** | 1.22 | 1.60 | 2.37 |
| **Llama-3.2-3B** | `GGUF_Q8_0` | **1.66** | 1.87 | 2.08 | 3.38 |
| **Llama-3.2-3B** | `GGUF_Q4_K_M` | **1.23** | 1.27 | 1.58 | 2.33 |
| **Phi-3.5-mini** | `GGUF_Q8_0` | **2.01** | 2.11 | 2.52 | 3.76 |
| **Phi-3.5-mini** | `GGUF_Q4_K_M` | **1.42** | 1.47 | 1.91 | 2.90 |

---

## Repository Structure

```text
├── scale_energy.py             # Main energy & throughput benchmark runner (HF + Ollama GGUF)
├── scale_eval.py               # Deterministic GSM8K evaluator via lm-eval (n=250 or full n=1,319)
├── fix_smollm2_hf_energy.py    # Chat-template patch for SmolLM2-1.7B HF energy trials
├── fix_smollm2_hf_eval.py      # Chat-template patch for SmolLM2-1.7B HF GSM8K evaluation
├── analyze_scaled.py           # Aggregates all 4 laptops + GSM8K, Pareto & PUE=1.20 carbon tables
├── robustness_stats.py         # Computes Welch 95% CIs & NVML GPU-only energy checks (Table 5)
├── generate_paper_figures.py   # Exports all 8 split-panel PDF/PNG figures (Figure_1a–Figure_4b)
├── Modelfile.*                 # Custom Ollama Modelfiles for local GGUF configurations
├── .zenodo.json                # Zenodo archive metadata (title, authors, MIT license)
├── CITATION.cff                # GitHub citation metadata
├── requirements.txt            # Python dependencies
├── results_scaled/             # Primary F15 dataset, master CSVs, eval_250/, eval_full/, paper_figures/
├── results_machines/           # Cross-hardware datasets (asus_rog_zephyrus_m16/, dell_7740/, dell_pro_16_cpu/)
└── legacy_phase1/              # Archived 2-model preliminary scripts & data
```

---

## Reproduction Guide

### 1. Environment Setup (Windows / Linux)

```powershell
git clone https://github.com/NiloySarker325/Sustainable-Green-AI-Model-Quantization.git
cd Sustainable-Green-AI-Model-Quantization

python -m venv green_ai_env
.\green_ai_env\Scripts\Activate.ps1

# Install PyTorch matching your CUDA driver (e.g., cu124 or cu130; use /whl/cpu for CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Pull GGUF Models into Ollama

```powershell
ollama pull hf.co/bartowski/SmolLM2-1.7B-Instruct-GGUF:Q8_0
ollama pull hf.co/bartowski/SmolLM2-1.7B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q8_0
ollama pull hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q8_0
ollama pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/bartowski/Phi-3.5-mini-instruct-GGUF:Q8_0
ollama pull hf.co/bartowski/Phi-3.5-mini-instruct-GGUF:Q4_K_M
```

### 3. Run Energy Telemetry Benchmarks

Keep the machine plugged into AC power on Best Performance mode with sleep disabled.

> **Important Windows Notes:**
> * Always query Ollama via `http://127.0.0.1:11434` (with `NO_PROXY="127.0.0.1,localhost"`) rather than `localhost:11434` to avoid Windows' ~2 s/prompt IPv6 (`::1`) refusal timeout.
> * On `transformers >= 5.x` on Windows, set `HF_DEACTIVATE_ASYNC_LOAD=1` and `USE_HUB_KERNELS=0` before running Hugging Face models to avoid native safetensors async-load access violations and `triton` import errors.

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:HF_DEACTIVATE_ASYNC_LOAD = "1"
$env:USE_HUB_KERNELS = "0"

# GGUF-only sweep (CPU-only or quick cross-hardware run)
python -u scale_energy.py --out results_machines/<machine_id> --machine <machine_id> --mode gguf_only

# Full 20-config GPU sweep (HF FP16/8-bit/4-bit + GGUF Q8_0/Q4_K_M)
python -u scale_energy.py --out results_machines/<machine_id> --machine <machine_id> --mode full --llama-repo unsloth/Llama-3.2-3B-Instruct

# Patch SmolLM2-1.7B HF trials with chat template so all 60 trials generate ~2,200+ tokens
python -u fix_smollm2_hf_energy.py --out results_machines/<machine_id>
```

### 4. Run Accuracy Evaluation, Statistical Checks & Figure Generation

GSM8K accuracy is deterministic (`do_sample=False`, temperature `0.0`) and only needs to be run once on a single CUDA machine:

```powershell
# All 20 configurations (n = 250)
python scale_eval.py

# Full-test-set GSM8K validation (n = 1,319) on the 12 core 3B & 3.8B configurations
python scale_eval.py --limit 1319 --out results_scaled/eval_full --mode gguf_only --models phi35
python scale_eval.py --limit 1319 --out results_scaled/eval_full --models qwen25 llama32 --llama-repo unsloth/Llama-3.2-3B-Instruct

# Aggregation, Welch 95% CIs / GPU-only robustness checks, and 8 split-panel figures
python analyze_scaled.py
python robustness_stats.py
python generate_paper_figures.py
```

---

## License

This project is licensed under the terms in [`LICENSE.txt`](LICENSE.txt).
