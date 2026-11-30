# Quantization Runtime Versus Bit-Width: Energy, Accuracy, and VRAM-Cliff Behavior of Small LLMs on Consumer Hardware

Empirical Green AI benchmark evaluating token-level energy consumption, decoding throughput, memory footprint, and mathematical reasoning accuracy across open-source small language models (`Qwen2.5-3B-Instruct` and `Phi-3.5-mini-instruct`) under five precision and runtime setups on an 8 GB consumer GPU.

![Cross-Model Pareto Frontier and Energy per Token](results_scaled/paper_figures/fig1_pareto_energy.png)

## Key Findings

* **Runtime architecture dominates bit-width in VRAM-resident models (`Qwen2.5-3B`):** Compressing weights with memory-first `bitsandbytes` 8-bit (`LLM.int8()`) **increases** energy per token by **+114.6%** (`10.69 ± 0.17 J/tok` vs. `4.98 ± 0.03 J/tok` in FP16) due to dynamic outlier-splitting kernel overhead. At the exact same 8-bit precision, inference-first `GGUF Q8_0` via Ollama cuts energy by **44.3%** (`2.77 ± 0.06 J/tok`), and `GGUF Q4_K_M` cuts it by **53.1%** (`2.34 ± 0.13 J/tok`).
* **The 8 GB VRAM cliff (`Phi-3.5-mini`):** Unquantized FP16 weights (`7.12 GB`) overflow usable 8 GB VRAM once CUDA contexts and KV caches load, forcing CPU RAM offloading. Throughput collapses to `4.17 ± 0.54 tok/s` and energy spikes to `21.21 ± 1.55 J/tok`. Moving to `GGUF Q4_K_M` eliminates the cliff, cutting energy by **88.1%** (`2.53 ± 0.05 J/tok`, `8.13×` faster) while retaining `73.2% ± 2.81%` 5-shot GSM8K accuracy.
* **Cross-model Pareto dominance:** Quantized `Phi-3.5-mini` (`GGUF Q4_K_M`) consumes **49.2% less energy per token** and runs **44.5% faster** than unquantized `Qwen2.5-3B` (`FP16`), while delivering **+7.6 percentage points higher** GSM8K math accuracy.
* **U.S. Data-Center Scale Impact (1B Queries):** Extrapolating to one billion production queries (`256 tok/query`, `PUE = 1.20`, `0.341 kg CO2e/kWh` U.S. grid intensity) yields savings of **225.4 to 1,594.4 MWh** and **76.9 to 543.7 metric tons of CO₂e**.

---

## Scaled Benchmark Results (3-Trial Energy Mean ± SD | GSM8K n=250)

| Model Family | Precision / Runtime | Footprint (GB) | Throughput (tok/s) | Energy / Token (J/tok) | Δ Energy vs. FP16 | GSM8K Acc. (%, n=250) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-3B** | `FP16` (HF) | 5.75 | 23.46 ± 0.56 | 4.98 ± 0.03 | Baseline | **65.6 ± 3.01** |
| **Qwen2.5-3B** | `8-bit` (bnb) | 3.16 | 6.56 ± 0.04 | 10.69 ± 0.17 | +114.6% | 63.2 ± 3.06 |
| **Qwen2.5-3B** | `4-bit_NF4` (bnb) | 1.87 | 19.17 ± 0.05 | 4.10 ± 0.02 | -17.6% | **65.6 ± 3.01** |
| **Qwen2.5-3B** | `GGUF_Q8_0` (Ollama) | 3.37 | 29.95 ± 0.06 | 2.77 ± 0.06 | -44.3% | 63.2 ± 3.06 |
| **Qwen2.5-3B** | `GGUF_Q4_K_M` (Ollama) | 1.96 | **35.13 ± 0.05** | **2.34 ± 0.13** | **-53.1%** | 61.6 ± 3.08 |
| **Phi-3.5-mini** | `FP16` (HF)* | 7.12 | 4.17 ± 0.54 | 21.21 ± 1.55 | Baseline | **82.4 ± 2.41** |
| **Phi-3.5-mini** | `8-bit` (bnb) | 3.74 | 14.72 ± 0.08 | 5.64 ± 0.02 | -73.4% | 78.0 ± 2.63 |
| **Phi-3.5-mini** | `4-bit_NF4` (bnb) | 2.05 | 29.58 ± 0.06 | 3.49 ± 0.00 | -83.5% | 77.6 ± 2.64 |
| **Phi-3.5-mini** | `GGUF_Q8_0` (Ollama) | 3.78 | 27.44 ± 0.04 | 3.17 ± 0.02 | -85.1% | 74.8 ± 2.75 |
| **Phi-3.5-mini** | `GGUF_Q4_K_M` (Ollama) | 2.23 | **33.90 ± 0.10** | **2.53 ± 0.05** | **-88.1%** | 73.2 ± 2.81 |

*\*Exceeds 8 GB VRAM headroom with KV cache and OS overhead, triggering host CPU offloading (VRAM cliff).*

### Additional Figures

<details>
<summary><strong>Figure 2: 8 GB VRAM Cliff & Multi-Trial Energy Stability</strong></summary>

![VRAM Cliff and Trial Stability](results_scaled/paper_figures/fig2_vram_cliff_stability.png)
</details>

<details>
<summary><strong>Figure 3: U.S. Production-Scale Electricity & Carbon Impact (1B Queries)</strong></summary>

![U.S. Data-Center Extrapolation](results_scaled/paper_figures/fig3_datacenter_impact.png)
</details>

---

## Hardware Testbed & Tooling

* **Host System:** ASUS TUF Gaming F15 (Model FX507VI), Windows 11 (AC power connected)
* **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (8 GB GDDR6 VRAM, Ada Lovelace)
* **CPU / RAM:** 13th Gen Intel Core i7 / 32 GB DDR5
* **Storage:** 2 TB Samsung 990 PRO NVMe SSD
* **Runtimes:** Hugging Face `transformers` + `bitsandbytes` vs. Ollama (`llama.cpp` CUDA backend)
* **Energy Telemetry:** CodeCarbon (NVML GPU + CPU/RAM estimation, 1 s polling)
* **Accuracy Evaluation:** EleutherAI `lm-evaluation-harness` (5-shot GSM8K, greedy decoding)

---

## Repository Structure

```text
├── scale_energy.py                        # Resumable 3-trial CodeCarbon profiler (all 10 configs)
├── scale_eval.py                          # Resumable 5-shot GSM8K runner (n=250, HF + Ollama)
├── analyze_scaled.py                      # Merges energy + accuracy CSVs & runs 1B-query extrapolation
├── generate_paper_figures.py              # Generates publication PNG & vector PDF figures (Figs. 1–3)
├── Modelfile.q8 / Modelfile.q4            # Ollama Modelfiles for Qwen2.5-3B GGUF models
├── Modelfile.phi35_q8 / Modelfile.phi35_q4# Ollama Modelfiles for Phi-3.5-mini GGUF models
├── results_scaled/
│   ├── energy_trials.csv                  # Raw 30-trial energy telemetry log
│   ├── energy_summary_scaled.csv          # Aggregated Mean ± SD energy metrics
│   ├── master_scaled_benchmark.csv        # Complete 10-configuration benchmark table
│   ├── datacenter_extrapolation_scaled.csv# U.S. 1B-query MWh & tCO2e projections
│   ├── eval_250/                          # Raw lm-eval JSON outputs (n=250)
│   └── paper_figures/                     # Publication 300 DPI PNG and vector PDF figures
├── requirements.txt
└── LICENSE
```

---

## Reproduction Steps

### 1. Create Environment & Install Dependencies
```powershell
python -m venv green_ai_env
.\green_ai_env\Scripts\Activate.ps1
pip install -r requirements.txt
```
Install a CUDA-enabled build of PyTorch matching your local NVIDIA driver from [pytorch.org](https://pytorch.org/get-started/locally/).

### 2. Register Local GGUF Models in Ollama
Download the `Q8_0` and `Q4_K_M` GGUF binaries for `Qwen2.5-3B-Instruct` and `Phi-3.5-mini-instruct`, update the `FROM` path inside each `Modelfile.*` (and `scale_energy.py`) to point to your local model directory, and register them with Ollama:
```powershell
ollama create qwen25-3b-q8 -f Modelfile.q8
ollama create qwen25-3b-q4 -f Modelfile.q4
ollama create phi35-q8 -f Modelfile.phi35_q8
ollama create phi35-q4 -f Modelfile.phi35_q4
```

### 3. Run Profiling, Evaluation, and Figure Generation
```powershell
# 1. Run 3-trial energy profiling across all 10 configurations
python scale_energy.py

# 2. Run 5-shot GSM8K accuracy benchmark (n=250) across all 10 configurations
python scale_eval.py

# 3. Generate master benchmark tables and U.S. data-center extrapolations
python analyze_scaled.py

# 4. Generate publication-grade figures (PNG & PDF)
python generate_paper_figures.py
```

---

## Citation

If you use this benchmark code or dataset in your research, please cite:

```bibtex
@misc{bappy2026runtime,
  author       = {Niloy Sarker Bappy},
  title        = {Quantization Runtime Versus Bit-Width: Energy, Accuracy, and VRAM-Cliff Behavior of Small LLMs on Consumer Hardware},
  year         = {2026},
  howpublished = {\url{[https://github.com/NiloySarker325/Sustainable-Green-AI-Model-Quantization](https://github.com/NiloySarker325/Sustainable-Green-AI-Model-Quantization)}}
}
```