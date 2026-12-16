import glob
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Helper to Extract GSM8K Accuracy ---
def extract_gsm8k(folder):
    json_files = glob.glob(f"{folder}/**/*.json", recursive=True)
    if not json_files:
        print(f"Warning: No JSON found in {folder}")
        return None
    latest_file = max(json_files)
    with open(latest_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    res = data.get("results", data).get("gsm8k", {})
    for prefix in ["exact_match,flexible-extract", "exact_match,strict-match", "exact_match"]:
        for k, v in res.items():
            if k.startswith(prefix) and "stderr" not in k and isinstance(v, (int, float)):
                return round(v * 100, 2)
    return None

# --- 2. Load Both Models ---
models_meta = [
    {
        "label": "Qwen2.5-3B",
        "energy_csv": "results/energy_summary.csv",
        "eval_dirs": {
            "FP16": "results/eval_fp16",
            "8-bit": "results/eval_8bit",
            "4-bit_NF4": "results/eval_4bit",
            "GGUF_Q8_0": "results/eval_gguf_q8",
            "GGUF_Q4_K_M": "results/eval_gguf_q4",
        },
    },
    {
        "label": "Phi-3.5-mini",
        "energy_csv": "results/phi35/energy_summary.csv",
        "eval_dirs": {
            "FP16": "results/phi35/eval_fp16",
            "8-bit": "results/phi35/eval_8bit",
            "4-bit_NF4": "results/phi35/eval_4bit",
            "GGUF_Q8_0": "results/phi35/eval_gguf_q8",
            "GGUF_Q4_K_M": "results/phi35/eval_gguf_q4",
        },
    },
]

all_frames = []
for m in models_meta:
    df = pd.read_csv(m["energy_csv"])
    df["Model_Short"] = m["label"]
    df["GSM8K_%"] = df["Precision"].map(lambda p: extract_gsm8k(m["eval_dirs"][p]))
    fp16_j = df.loc[df["Precision"] == "FP16", "Joules_per_Token"].values[0]
    df["Energy_vs_FP16_%"] = ((df["Joules_per_Token"] - fp16_j) / fp16_j * 100).round(1)
    all_frames.append(df)

master_df = pd.concat(all_frames, ignore_index=True)
master_df.to_csv("results/master_benchmark.csv", index=False)

print("\n=== MASTER 10-POINT BENCHMARK TABLE ===")
cols = ["Model_Short", "Precision", "VRAM_GB", "Throughput_tok_s", "Joules_per_Token", "Energy_vs_FP16_%", "GSM8K_%"]
print(master_df[cols].to_string(index=False))

# --- 3. U.S. Data-Center Scale Extrapolation (Per 1 Billion Queries) ---
QUERIES = 1_000_000_000
TOKENS_PER_QUERY = 256
PUE = 1.20                      # Hyperscale data-center Power Usage Effectiveness
US_GRID_KG_CO2_PER_KWH = 0.341  # eGRID2024 U.S. national average

extrap_rows = []
for _, row in master_df.iterrows():
    total_tokens = QUERIES * TOKENS_PER_QUERY
    # Joules -> kWh (/ 3.6e6) -> MWh (/ 1000), multiplied by PUE
    mwh = (row["Joules_per_Token"] * total_tokens / 3_600_000_000) * PUE
    metric_tons_co2 = (mwh * 1000 * US_GRID_KG_CO2_PER_KWH) / 1000
    extrap_rows.append({
        "Model": row["Model_Short"],
        "Precision": row["Precision"],
        "MWh_per_1B_Queries": round(mwh, 1),
        "Metric_Tons_CO2e": round(metric_tons_co2, 1),
    })

extrap_df = pd.DataFrame(extrap_rows)
extrap_df.to_csv("results/datacenter_extrapolation.csv", index=False)

print("\n=== U.S. DATA-CENTER EXTRAPOLATION (1B Queries @ 256 tok/query, PUE=1.2, eGRID2024=0.341 kg/kWh) ===")
print(extrap_df.to_string(index=False))

# Print headline savings (FP16 -> GGUF_Q8_0 and GGUF_Q4_K_M)
print("\n=== HEADLINE SAVINGS VS. FP16 (PER 1B QUERIES) ===")
for model_name in ["Qwen2.5-3B", "Phi-3.5-mini"]:
    sub = extrap_df[extrap_df["Model"] == model_name].set_index("Precision")
    fp16_mwh, fp16_co2 = sub.loc["FP16", "MWh_per_1B_Queries"], sub.loc["FP16", "Metric_Tons_CO2e"]
    for target in ["GGUF_Q8_0", "GGUF_Q4_K_M"]:
        saved_mwh = fp16_mwh - sub.loc[target, "MWh_per_1B_Queries"]
        saved_co2 = fp16_co2 - sub.loc[target, "Metric_Tons_CO2e"]
        print(f"{model_name} (FP16 -> {target}): Saves {saved_mwh:,.1f} MWh & {saved_co2:,.1f} metric tons CO2e")

# --- 4. Publication-Grade Cross-Model Visualization ---
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

prec_order = ["FP16", "8-bit", "4-bit_NF4", "GGUF_Q8_0", "GGUF_Q4_K_M"]
model_styles = {
    "Qwen2.5-3B": {"color": "#1f77b4", "marker": "o"},
    "Phi-3.5-mini": {"color": "#d62728", "marker": "s"},
}

offsets = {
    ("Phi-3.5-mini", "GGUF_Q8_0"): (-18, 12),
    ("Phi-3.5-mini", "4-bit_NF4"): (22, -16),
    ("Phi-3.5-mini", "FP16"): (-10, -18),
    ("Phi-3.5-mini", "GGUF_Q4_K_M"): (18, 10),
    ("Qwen2.5-3B", "GGUF_Q4_K_M"): (18, -14),
}

# Panel 1: Cross-Model Energy vs. GSM8K Pareto Frontier
ax1 = axes[0]
for model_name, style in model_styles.items():
    sub = master_df[master_df["Model_Short"] == model_name]
    ax1.scatter(
        sub["Joules_per_Token"],
        sub["GSM8K_%"],
        s=sub["VRAM_GB"] * 65,
        color=style["color"],
        marker=style["marker"],
        alpha=0.85,
        edgecolors="black",
        linewidth=1.1,
        label=model_name,
        zorder=3,
    )
    for _, r in sub.iterrows():
        xy = offsets.get((model_name, r["Precision"]), (0, 10))
        ax1.annotate(
            f"{r['Precision']}",
            (r["Joules_per_Token"], r["GSM8K_%"]),
            textcoords="offset points",
            xytext=xy,
            ha="center",
            fontsize=8,
            fontweight="bold",
            color=style["color"],
        )

ax1.set_title("Cross-Model Energy–Accuracy Pareto Frontier\n(Bubble Size = VRAM/File Size)", fontsize=11, fontweight="bold")
ax1.set_xlabel("Energy per Token (Joules/tok) — Lower is Better")
ax1.set_ylabel("GSM8K Math Accuracy (%) — Higher is Better")
ax1.set_xlim(0, 30.5)
ax1.set_ylim(58, 84)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(title="Model Family", loc="lower right")

# Panel 2: Grouped Bar Chart of Energy per Token
ax2 = axes[1]
x = np.arange(len(prec_order))
width = 0.36

qwen_vals = [master_df[(master_df["Model_Short"] == "Qwen2.5-3B") & (master_df["Precision"] == p)]["Joules_per_Token"].values[0] for p in prec_order]
phi_vals = [master_df[(master_df["Model_Short"] == "Phi-3.5-mini") & (master_df["Precision"] == p)]["Joules_per_Token"].values[0] for p in prec_order]

b1 = ax2.bar(x - width/2, qwen_vals, width, label="Qwen2.5-3B (3B)", color="#1f77b4", edgecolor="black", alpha=0.85)
b2 = ax2.bar(x + width/2, phi_vals, width, label="Phi-3.5-mini (3.8B)", color="#d62728", edgecolor="black", alpha=0.85)

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width()/2, h),
                     textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8, fontweight="bold")

ax2.set_title("Energy per Token by Runtime & Architecture\n(Note the 8 GB VRAM Cliff on Phi-3.5 FP16)", fontsize=11, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(prec_order, rotation=15)
ax2.set_ylabel("Energy per Token (Joules/tok)")
ax2.set_ylim(0, max(phi_vals) * 1.15)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.savefig("results/cross_model_tradeoff.png", dpi=300)
print("\nSaved cross-model chart to results/cross_model_tradeoff.png")
plt.show()