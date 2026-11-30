import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

IN_DIR = "results_scaled"
FIG_DIR = os.path.join(IN_DIR, "paper_figures")
os.makedirs(FIG_DIR, exist_ok=True)

master_df = pd.read_csv(os.path.join(IN_DIR, "master_scaled_benchmark.csv"))
trials_df = pd.read_csv(os.path.join(IN_DIR, "energy_trials.csv"))
extrap_df = pd.read_csv(os.path.join(IN_DIR, "datacenter_extrapolation_scaled.csv"))

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
})

prec_order = ["FP16", "8-bit", "4-bit_NF4", "GGUF_Q8_0", "GGUF_Q4_K_M"]
model_styles = {
    "Qwen2.5-3B": {"color": "#1f77b4", "marker": "o"},
    "Phi-3.5-mini": {"color": "#d62728", "marker": "s"},
}

def save_fig(fig, name):
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved {name}.png and {name}.pdf")

# =====================================================================
# FIGURE 1: Cross-Model Pareto Frontier & Energy per Token
# =====================================================================
fig1, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

offsets_f1 = {
    ("Qwen2.5-3B", "FP16"):        (18,   4, "left"),
    ("Qwen2.5-3B", "4-bit_NF4"):   (-14, 18, "right"),
    ("Qwen2.5-3B", "GGUF_Q8_0"):   (-10, 14, "left"),
    ("Qwen2.5-3B", "GGUF_Q4_K_M"): (14, -22, "left"),
    ("Qwen2.5-3B", "8-bit"):       (14,   0, "left"),
    ("Phi-3.5-mini", "FP16"):      (-18,-18, "right"),
    ("Phi-3.5-mini", "8-bit"):     (16,   4, "left"),
    ("Phi-3.5-mini", "4-bit_NF4"): (-14, 16, "right"),
    ("Phi-3.5-mini", "GGUF_Q8_0"): (18,   0, "left"),
    ("Phi-3.5-mini", "GGUF_Q4_K_M"):(18,-16, "left"),
}

ax1 = axes[0]
for model_name, style in model_styles.items():
    sub = master_df[master_df["Model_Short"] == model_name]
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
        dx, dy, ha = offsets_f1.get((model_name, r["Precision"]), (0, 12, "center"))
        ax1.annotate(
            r["Precision"], (r["Joules_Mean"], r["GSM8K_%"]),
            textcoords="offset points", xytext=(dx, dy), ha=ha, va="center",
            fontsize=8, fontweight="bold", color=style["color"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
            arrowprops=dict(arrowstyle="-", color=style["color"], lw=0.8, alpha=0.6),
            zorder=4,
        )

ax1.set_title("(a) Cross-Model Energy–Accuracy Pareto Frontier\n(3-Trial Mean ± SD | GSM8K n=250 ± SE)")
ax1.set_xlabel("Energy per Token (Joules/tok) — Lower is Better")
ax1.set_ylabel("GSM8K Math Accuracy (%) — Higher is Better")
ax1.set_xlim(0, 24.5)
ax1.set_ylim(55, 86)
ax1.grid(True, linestyle="--", alpha=0.45)
ax1.legend(title="Model Family", loc="lower right")

ax2 = axes[1]
x = np.arange(len(prec_order))
width = 0.36
q_means = [master_df[(master_df["Model_Short"] == "Qwen2.5-3B") & (master_df["Precision"] == p)]["Joules_Mean"].values[0] for p in prec_order]
q_sds   = [master_df[(master_df["Model_Short"] == "Qwen2.5-3B") & (master_df["Precision"] == p)]["Joules_SD"].values[0] for p in prec_order]
p_means = [master_df[(master_df["Model_Short"] == "Phi-3.5-mini") & (master_df["Precision"] == p)]["Joules_Mean"].values[0] for p in prec_order]
p_sds   = [master_df[(master_df["Model_Short"] == "Phi-3.5-mini") & (master_df["Precision"] == p)]["Joules_SD"].values[0] for p in prec_order]

b1 = ax2.bar(x - width/2, q_means, width, yerr=q_sds, capsize=4, label="Qwen2.5-3B (3.09B)", color="#1f77b4", edgecolor="black", alpha=0.88)
b2 = ax2.bar(x + width/2, p_means, width, yerr=p_sds, capsize=4, label="Phi-3.5-mini (3.82B)", color="#d62728", edgecolor="black", alpha=0.88)

for bars, sds in [(b1, q_sds), (b2, p_sds)]:
    for bar, sd in zip(bars, sds):
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width()/2, h + sd),
                     textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8, fontweight="bold")

ax2.set_title("(b) Energy per Token by Runtime & Architecture\n(3-Trial Mean ± SD)")
ax2.set_xticks(x)
ax2.set_xticklabels(prec_order, rotation=15)
ax2.set_ylabel("Energy per Token (Joules/tok)")
ax2.set_ylim(0, max(p_means) * 1.2)
ax2.grid(axis="y", linestyle="--", alpha=0.45)
ax2.legend()

plt.tight_layout()
save_fig(fig1, "fig1_pareto_energy")
plt.close(fig1)

# =====================================================================
# FIGURE 2: 8 GB VRAM Cliff & Multi-Trial Thermal Stability
# =====================================================================
fig2, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

# Panel A: Memory Footprint vs. Decoding Throughput
ax1 = axes[0]
ax1.axvspan(6.6, 8.0, color="#ffcccc", alpha=0.45, label="OS + KV Cache Overhead Zone")
ax1.axvline(8.0, color="#990000", linestyle="--", linewidth=1.8, label="8.0 GB Physical VRAM Ceiling")

offsets_f2 = {
    ("Qwen2.5-3B", "FP16"):        (-14,  12, "right"),
    ("Qwen2.5-3B", "8-bit"):       (14,  -12, "left"),
    ("Qwen2.5-3B", "4-bit_NF4"):   (14,  -14, "left"),
    ("Qwen2.5-3B", "GGUF_Q8_0"):   (14,   10, "left"),
    ("Qwen2.5-3B", "GGUF_Q4_K_M"): (14,    6, "left"),
    ("Phi-3.5-mini", "FP16"):      (-16,  16, "right"),
    ("Phi-3.5-mini", "8-bit"):     (14,   -8, "left"),
    ("Phi-3.5-mini", "4-bit_NF4"): (14,  -14, "left"),
    ("Phi-3.5-mini", "GGUF_Q8_0"): (14,  -10, "left"),
    ("Phi-3.5-mini", "GGUF_Q4_K_M"):(14,  -6, "left"),
}

for model_name, style in model_styles.items():
    sub = master_df[master_df["Model_Short"] == model_name]
    ax1.errorbar(
        sub["VRAM_GB"], sub["Throughput_Mean"], yerr=sub["Throughput_SD"],
        fmt="none", ecolor=style["color"], elinewidth=1.2, capsize=3, alpha=0.7, zorder=2
    )
    ax1.scatter(
        sub["VRAM_GB"], sub["Throughput_Mean"],
        s=90, color=style["color"], marker=style["marker"],
        edgecolors="black", linewidth=1.0, label=model_name, zorder=3
    )
    for _, r in sub.iterrows():
        dx, dy, ha = offsets_f2.get((model_name, r["Precision"]), (0, 10, "center"))
        ax1.annotate(
            r["Precision"], (r["VRAM_GB"], r["Throughput_Mean"]),
            textcoords="offset points", xytext=(dx, dy), ha=ha, va="center",
            fontsize=7.8, fontweight="bold", color=style["color"],
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
            arrowprops=dict(arrowstyle="-", color=style["color"], lw=0.7, alpha=0.55),
            zorder=4,
        )

ax1.set_title("(a) Memory Footprint vs. Decoding Throughput\n(Illustrating the 8 GB RTX 4070 VRAM Cliff)")
ax1.set_xlabel("Model Memory / File Footprint (GB)")
ax1.set_ylabel("Throughput (Tokens/sec) — Higher is Better")
ax1.set_xlim(1.3, 8.4)
ax1.set_ylim(0, 40)
ax1.grid(True, linestyle="--", alpha=0.45)
ax1.legend(loc="upper right", fontsize=8)

# Panel B: Trial-to-Trial Energy Stability (Trials 1 -> 2 -> 3)
ax2 = axes[1]
tracked_configs = [
    ("Phi-3.5-mini", "FP16",        "#d62728", "s", "-",  "Phi-3.5 FP16 (VRAM Cliff)"),
    ("Qwen2.5-3B",   "8-bit",       "#ff7f0e", "o", "--", "Qwen2.5 8-bit (bnb penalty)"),
    ("Qwen2.5-3B",   "FP16",        "#1f77b4", "o", "-",  "Qwen2.5 FP16 (VRAM-resident)"),
    ("Phi-3.5-mini", "GGUF_Q8_0",   "#9467bd", "s", "-.", "Phi-3.5 GGUF_Q8_0"),
    ("Phi-3.5-mini", "GGUF_Q4_K_M", "#2ca02c", "s", "-",  "Phi-3.5 GGUF_Q4_K_M"),
    ("Qwen2.5-3B",   "GGUF_Q4_K_M", "#17becf", "o", ":",  "Qwen2.5 GGUF_Q4_K_M"),
]

for m_name, prec, col, mk, ls, lbl in tracked_configs:
    sub = trials_df[(trials_df["Model_Short"] == m_name) & (trials_df["Precision"] == prec)].sort_values("Trial")
    ax2.plot(sub["Trial"], sub["Joules_per_Token"], color=col, marker=mk, linestyle=ls,
             linewidth=2.0, markersize=7, label=lbl)

ax2.set_title("(b) Trial-to-Trial Energy Stability Across 3 Consecutive Runs\n(15s Thermal Cooldown Between Trials)")
ax2.set_xlabel("Consecutive Profiling Trial")
ax2.set_ylabel("Measured Energy per Token (Joules/tok)")
ax2.set_xticks([1, 2, 3])
ax2.set_xticklabels(["Trial 1", "Trial 2", "Trial 3"])
ax2.set_ylim(0, 26)
ax2.grid(True, linestyle="--", alpha=0.45)
ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.63), fontsize=8)

plt.tight_layout()
save_fig(fig2, "fig2_vram_cliff_stability")
plt.close(fig2)

# =====================================================================
# FIGURE 3: U.S. Data-Center Scale Electricity & Carbon Impact (1B Queries)
# =====================================================================
fig3, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
US_GRID = 0.341  # kg CO2e / kWh

# Panel A: Total Electricity (MWh) & Carbon (tCO2e) per 1B Queries
ax1 = axes[0]
q_mwh = [extrap_df[(extrap_df["Model"] == "Qwen2.5-3B") & (extrap_df["Precision"] == p)]["MWh_per_1B"].values[0] for p in prec_order]
q_msd = [extrap_df[(extrap_df["Model"] == "Qwen2.5-3B") & (extrap_df["Precision"] == p)]["MWh_SD"].values[0] for p in prec_order]
p_mwh = [extrap_df[(extrap_df["Model"] == "Phi-3.5-mini") & (extrap_df["Precision"] == p)]["MWh_per_1B"].values[0] for p in prec_order]
p_msd = [extrap_df[(extrap_df["Model"] == "Phi-3.5-mini") & (extrap_df["Precision"] == p)]["MWh_SD"].values[0] for p in prec_order]

b1 = ax1.bar(x - width/2, q_mwh, width, yerr=q_msd, capsize=3.5, label="Qwen2.5-3B", color="#1f77b4", edgecolor="black", alpha=0.88)
b2 = ax1.bar(x + width/2, p_mwh, width, yerr=p_msd, capsize=3.5, label="Phi-3.5-mini", color="#d62728", edgecolor="black", alpha=0.88)

for bars, sds in [(b1, q_msd), (b2, p_msd)]:
    for bar, sd in zip(bars, sds):
        h = bar.get_height()
        ax1.annotate(f"{h:,.0f}", (bar.get_x() + bar.get_width()/2, h + sd),
                     textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.8, fontweight="bold")

ymax = max(p_mwh) * 1.18
ax1.set_ylim(0, ymax)
ax1.set_xticks(x)
ax1.set_xticklabels(prec_order, rotation=15)
ax1.set_ylabel("Electricity Demand (MWh per 1B Queries)")
ax1.set_title("(a) Total Electricity & Carbon per 1 Billion Queries\n(256 tok/query, PUE=1.20, eGRID=0.341 kg CO₂e/kWh)")
ax1.grid(axis="y", linestyle="--", alpha=0.45)
ax1.legend(loc="upper right")

# Synchronized Right Axis for Metric Tons CO2e
ax1_r = ax1.twinx()
ax1_r.set_ylim(0, ymax * US_GRID)
ax1_r.set_ylabel("Carbon Emissions (Metric Tons CO₂e)")

# Panel B: Net Savings vs. FP16 Baseline (Negative = Energy Penalty)
ax2 = axes[1]
quant_only = ["8-bit", "4-bit_NF4", "GGUF_Q8_0", "GGUF_Q4_K_M"]
xq = np.arange(len(quant_only))

q_fp16 = extrap_df[(extrap_df["Model"] == "Qwen2.5-3B") & (extrap_df["Precision"] == "FP16")]["MWh_per_1B"].values[0]
p_fp16 = extrap_df[(extrap_df["Model"] == "Phi-3.5-mini") & (extrap_df["Precision"] == "FP16")]["MWh_per_1B"].values[0]

q_saved = [q_fp16 - extrap_df[(extrap_df["Model"] == "Qwen2.5-3B") & (extrap_df["Precision"] == p)]["MWh_per_1B"].values[0] for p in quant_only]
p_saved = [p_fp16 - extrap_df[(extrap_df["Model"] == "Phi-3.5-mini") & (extrap_df["Precision"] == p)]["MWh_per_1B"].values[0] for p in quant_only]

s1 = ax2.bar(xq - width/2, q_saved, width, label="Qwen2.5-3B (vs. FP16)", color="#1f77b4", edgecolor="black", alpha=0.88)
s2 = ax2.bar(xq + width/2, p_saved, width, label="Phi-3.5-mini (vs. FP16)", color="#d62728", edgecolor="black", alpha=0.88)
ax2.axhline(0, color="black", linewidth=1.1)

for bars in (s1, s2):
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 4 if h >= 0 else -5
        sign = "+" if h > 0 else ""
        ax2.annotate(f"{sign}{h:,.0f}", (bar.get_x() + bar.get_width()/2, h),
                     textcoords="offset points", xytext=(0, dy), ha="center", va=va, fontsize=7.8, fontweight="bold")

ymin_s, ymax_s = -650, 1850
ax2.set_ylim(ymin_s, ymax_s)
ax2.set_xticks(xq)
ax2.set_xticklabels(quant_only, rotation=12)
ax2.set_ylabel("Net Electricity Saved vs. FP16 (MWh)")
ax2.set_title("(b) Net Energy & Carbon Avoided vs. FP16 Baseline\n(Positive = Saved; Negative = Energy Penalty)")
ax2.grid(axis="y", linestyle="--", alpha=0.45)
ax2.legend(loc="upper left")

ax2_r = ax2.twinx()
ax2_r.set_ylim(ymin_s * US_GRID, ymax_s * US_GRID)
ax2_r.set_ylabel("Net Carbon Avoided (Metric Tons CO₂e)")

plt.tight_layout()
save_fig(fig3, "fig3_datacenter_impact")
plt.close(fig3)

print(f"\nAll 3 publication figures saved to: {FIG_DIR}")