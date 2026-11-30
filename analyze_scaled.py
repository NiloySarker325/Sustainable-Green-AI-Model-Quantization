import os
import glob
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = "results_scaled"
ENERGY_CSV = os.path.join(OUT_DIR, "energy_summary_scaled.csv")
EVAL_BASE = os.path.join(OUT_DIR, "eval_250")

def extract_gsm8k_with_stderr(folder):
    json_files = glob.glob(f"{folder}/**/*.json", recursive=True)
    if not json_files:
        print(f"Warning: No JSON found in {folder}")
        return None, None
    latest_file = max(json_files)
    with open(latest_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    res = data.get("results", data).get("gsm8k", {})

    acc, stderr = None, None
    for prefix in ["exact_match,flexible-extract", "exact_match,strict-match", "exact_match"]:
        for k, v in res.items():
            if k.startswith(prefix) and "stderr" not in k and isinstance(v, (int, float)):
                acc = round(v * 100, 2)
                # Find matching stderr key
                stderr_key = k.replace("exact_match", "exact_match_stderr")
                if stderr_key in res and isinstance(res[stderr_key], (int, float)):
                    stderr = round(res[stderr_key] * 100, 2)
                break
        if acc is not None:
            break
    return acc, stderr

# --- 1. Merge Scaled Energy (Mean ± SD) and GSM8K (n=250) ---
df = pd.read_csv(ENERGY_CSV)
folder_map = {"Qwen2.5-3B": "qwen25", "Phi-3.5-mini": "phi35"}

accs, stderrs = [], []
for _, row in df.iterrows():
    eval_dir = os.path.join(EVAL_BASE, folder_map[row["Model_Short"]], row["Precision"])
    a, se = extract_gsm8k_with_stderr(eval_dir)
    accs.append(a)
    stderrs.append(se)

df["GSM8K_%"] = accs
df["GSM8K_Stderr_%"] = stderrs

# Compute % Energy Change vs FP16 per model
energy_vs_fp16 = []
for _, row in df.iterrows():
    fp16_j = df[(df["Model_Short"] == row["Model_Short"]) & (df["Precision"] == "FP16")]["Joules_Mean"].values[0]
    energy_vs_fp16.append(round((row["Joules_Mean"] - fp16_j) / fp16_j * 100, 1))
df["Energy_vs_FP16_%"] = energy_vs_fp16

master_csv = os.path.join(OUT_DIR, "master_scaled_benchmark.csv")
df.to_csv(master_csv, index=False)

print("\n=== MASTER SCALED BENCHMARK (3-Trial Energy Mean ± SD | GSM8K n=250) ===")
cols = ["Model_Short", "Precision", "VRAM_GB", "Throughput_Mean", "Joules_Mean", "Joules_SD", "Energy_vs_FP16_%", "GSM8K_%", "GSM8K_Stderr_%"]
print(df[cols].to_string(index=False))

# --- 2. U.S. Data-Center Scale Extrapolation (Per 1 Billion Queries) ---
QUERIES = 1_000_000_000
TOKENS_PER_QUERY = 256
PUE = 1.20
US_GRID_KG_CO2_PER_KWH = 0.341  # eGRID2024 U.S. national average

extrap_rows = []
for _, row in df.iterrows():
    total_tokens = QUERIES * TOKENS_PER_QUERY
    mwh = (row["Joules_Mean"] * total_tokens / 3_600_000_000) * PUE
    mwh_sd = (row["Joules_SD"] * total_tokens / 3_600_000_000) * PUE
    co2_tons = (mwh * 1000 * US_GRID_KG_CO2_PER_KWH) / 1000
    extrap_rows.append({
        "Model": row["Model_Short"],
        "Precision": row["Precision"],
        "MWh_per_1B": round(mwh, 1),
        "MWh_SD": round(mwh_sd, 1),
        "Metric_Tons_CO2e": round(co2_tons, 1),
    })

extrap_df = pd.DataFrame(extrap_rows)
extrap_df.to_csv(os.path.join(OUT_DIR, "datacenter_extrapolation_scaled.csv"), index=False)

print("\n=== U.S. DATA-CENTER EXTRAPOLATION (1B Queries @ 256 tok/query, PUE=1.2, eGRID2024=0.341 kg/kWh) ===")
print(extrap_df.to_string(index=False))

print("\n=== HEADLINE SAVINGS VS. FP16 (PER 1B QUERIES) ===")
for model_name in ["Qwen2.5-3B", "Phi-3.5-mini"]:
    sub = extrap_df[extrap_df["Model"] == model_name].set_index("Precision")
    fp16_mwh, fp16_co2 = sub.loc["FP16", "MWh_per_1B"], sub.loc["FP16", "Metric_Tons_CO2e"]
    for target in ["GGUF_Q8_0", "GGUF_Q4_K_M"]:
        saved_mwh = fp16_mwh - sub.loc[target, "MWh_per_1B"]
        saved_co2 = fp16_co2 - sub.loc[target, "Metric_Tons_CO2e"]
        print(f"{model_name} (FP16 -> {target}): Saves {saved_mwh:,.1f} MWh & {saved_co2:,.1f} metric tons CO2e")

# --- 3. Publication-Grade Figure with Error Bars ---
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6))

prec_order = ["FP16", "8-bit", "4-bit_NF4", "GGUF_Q8_0", "GGUF_Q4_K_M"]
model_styles = {
    "Qwen2.5-3B": {"color": "#1f77b4", "marker": "o"},
    "Phi-3.5-mini": {"color": "#d62728", "marker": "s"},
}

# Format: (Model, Precision): (dx, dy, horizontal_alignment)
offsets = {
    ("Qwen2.5-3B", "FP16"):        (18,   4, "left"),
    ("Qwen2.5-3B", "4-bit_NF4"):   (-14, 16, "right"),
    ("Qwen2.5-3B", "GGUF_Q8_0"):   (-14, 12, "right"),
    ("Qwen2.5-3B", "GGUF_Q4_K_M"): (14, -22, "left"),
    ("Qwen2.5-3B", "8-bit"):       (14,   0, "left"),
    ("Phi-3.5-mini", "FP16"):      (-18,-18, "right"),
    ("Phi-3.5-mini", "8-bit"):     (16,   4, "left"),
    ("Phi-3.5-mini", "4-bit_NF4"): (-14, 16, "right"),
    ("Phi-3.5-mini", "GGUF_Q8_0"): (18,   0, "left"),
    ("Phi-3.5-mini", "GGUF_Q4_K_M"):(18,-16, "left"),
}

# Panel 1: Pareto Frontier with X (SD) and Y (Stderr) Error Bars
ax1 = axes[0]
for model_name, style in model_styles.items():
    sub = df[df["Model_Short"] == model_name]
    ax1.errorbar(
        sub["Joules_Mean"], sub["GSM8K_%"],
        xerr=sub["Joules_SD"], yerr=sub["GSM8K_Stderr_%"],
        fmt="none", ecolor=style["color"], elinewidth=1.2, capsize=3, alpha=0.6, zorder=2
    )
    ax1.scatter(
        sub["Joules_Mean"], sub["GSM8K_%"],
        s=sub["VRAM_GB"] * 65, color=style["color"], marker=style["marker"],
        alpha=0.88, edgecolors="black", linewidth=1.1, label=model_name, zorder=3
    )
    for _, r in sub.iterrows():
        dx, dy, ha = offsets.get((model_name, r["Precision"]), (0, 12, "center"))
        ax1.annotate(
            f"{r['Precision']}", (r["Joules_Mean"], r["GSM8K_%"]),
            textcoords="offset points", xytext=(dx, dy), ha=ha, va="center",
            fontsize=8, fontweight="bold", color=style["color"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
            arrowprops=dict(arrowstyle="-", color=style["color"], lw=0.8, alpha=0.6),
            zorder=4,
        )

ax1.set_title("Cross-Model Energy–Accuracy Pareto Frontier\n(3-Trial Mean ± SD | GSM8K n=250 ± Stderr)", fontsize=11, fontweight="bold")
ax1.set_xlabel("Energy per Token (Joules/tok) — Lower is Better")
ax1.set_ylabel("GSM8K Math Accuracy (%) — Higher is Better")
ax1.set_xlim(0, 24.5)
ax1.set_ylim(55, 85)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(title="Model Family", loc="lower right")

# Panel 2: Grouped Bar Chart with SD Error Bars
ax2 = axes[1]
x = np.arange(len(prec_order))
width = 0.36

qwen_means = [df[(df["Model_Short"] == "Qwen2.5-3B") & (df["Precision"] == p)]["Joules_Mean"].values[0] for p in prec_order]
qwen_sds = [df[(df["Model_Short"] == "Qwen2.5-3B") & (df["Precision"] == p)]["Joules_SD"].values[0] for p in prec_order]
phi_means = [df[(df["Model_Short"] == "Phi-3.5-mini") & (df["Precision"] == p)]["Joules_Mean"].values[0] for p in prec_order]
phi_sds = [df[(df["Model_Short"] == "Phi-3.5-mini") & (df["Precision"] == p)]["Joules_SD"].values[0] for p in prec_order]

b1 = ax2.bar(x - width/2, qwen_means, width, yerr=qwen_sds, capsize=4, label="Qwen2.5-3B (3B)", color="#1f77b4", edgecolor="black", alpha=0.85)
b2 = ax2.bar(x + width/2, phi_means, width, yerr=phi_sds, capsize=4, label="Phi-3.5-mini (3.8B)", color="#d62728", edgecolor="black", alpha=0.85)

for bars, sds in [(b1, qwen_sds), (b2, phi_sds)]:
    for bar, sd in zip(bars, sds):
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width()/2, h + sd),
                     textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8, fontweight="bold")

ax2.set_title("Energy per Token by Runtime & Architecture\n(3-Trial Mean ± SD)", fontsize=11, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(prec_order, rotation=15)
ax2.set_ylabel("Energy per Token (Joules/tok)")
ax2.set_ylim(0, max(phi_means) * 1.18)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.legend()

plt.tight_layout()
chart_path = os.path.join(OUT_DIR, "final_scaled_tradeoff.png")
plt.savefig(chart_path, dpi=300)
print(f"\nSaved publication chart to {chart_path}")
plt.show()