import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Patch

IN_DIR = "results_scaled"
FIG_DIR = os.path.join(IN_DIR, "paper_figures")
os.makedirs(FIG_DIR, exist_ok=True)

master_df = pd.read_csv(os.path.join(IN_DIR, "master_scaled_benchmark.csv"))
trials_df = pd.read_csv(os.path.join(IN_DIR, "energy_trials.csv"))
extrap_df = pd.read_csv(os.path.join(IN_DIR, "datacenter_extrapolation_scaled.csv"))
master4_df = pd.read_csv(os.path.join(IN_DIR, "master_4machines_benchmark.csv"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODEL_ORDER = ["SmolLM2-1.7B", "Qwen2.5-3B", "Llama-3.2-3B", "Phi-3.5-mini"]
PREC_ORDER = ["FP16", "8-bit", "4-bit_NF4", "GGUF_Q8_0", "GGUF_Q4_K_M"]
SHORT_MODELS = ["SmolLM2\n(1.7B)", "Qwen2.5\n(3B)", "Llama-3.2\n(3B)", "Phi-3.5\n(3.8B cliff)"]

MODEL_COLORS = {
    "SmolLM2-1.7B": "#1f77b4",
    "Qwen2.5-3B":   "#ff7f0e",
    "Llama-3.2-3B": "#2ca02c",
    "Phi-3.5-mini": "#d62728",
}
PREC_MARKERS = {
    "FP16":        "o",
    "8-bit":       "X",
    "4-bit_NF4":   "s",
    "GGUF_Q8_0":   "^",
    "GGUF_Q4_K_M": "D",
}
PREC_LABELS = {
    "FP16":        "FP16 (HF)",
    "8-bit":       "8-bit (bnb)",
    "4-bit_NF4":   "4-bit NF4 (bnb)",
    "GGUF_Q8_0":   "GGUF Q8_0 (Ollama)",
    "GGUF_Q4_K_M": "GGUF Q4_K_M (Ollama)",
}

US_GRID = 0.341  # kg CO2e / kWh (eGRID U.S. national average)


def save_fig(fig, name):
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved {name}.png and {name}.pdf")


# =====================================================================
# FIGURE 1: 4-Model Energy-Accuracy Pareto Frontier & Runtime Breakdown
# =====================================================================
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8), gridspec_kw={"width_ratios": [1.18, 1.05]})

# Panel A: Pareto Frontier (Log X)
pareto_col = "Pareto_Optimal" if "Pareto_Optimal" in master_df.columns else None
if pareto_col:
    pareto = master_df[master_df[pareto_col]].sort_values("Joules_Mean")
    ax1.plot(pareto["Joules_Mean"], pareto["GSM8K_%"], linestyle="--", color="#333333", lw=1.5, alpha=0.85, zorder=2)

for _, r in master_df.iterrows():
    is_p = bool(r[pareto_col]) if pareto_col else False
    ax1.errorbar(
        r["Joules_Mean"], r["GSM8K_%"],
        xerr=r["Joules_SD"], yerr=r["GSM8K_Stderr_%"],
        fmt=PREC_MARKERS[r["Precision"]],
        color=MODEL_COLORS[r["Model_Short"]],
        markersize=9.2 if is_p else 7.2,
        markeredgecolor="black" if is_p else "white",
        markeredgewidth=1.15 if is_p else 0.65,
        elinewidth=0.9, capsize=2.3, alpha=0.94, zorder=4,
    )

annots_f1 = [
    ("SmolLM2-1.7B", "GGUF_Q4_K_M", "SmolLM2 Q4\n(0.72 J/t, 43.2%)", (12, -20)),
    ("SmolLM2-1.7B", "GGUF_Q8_0",   "SmolLM2 Q8\n(1.01 J/t, 47.2%)", (14, -4)),
    ("Qwen2.5-3B",   "GGUF_Q4_K_M", "Qwen2.5 Q4\n(1.22 J/t, 61.6%)", (-84, 12)),
    ("Phi-3.5-mini", "GGUF_Q4_K_M", "Phi-3.5 Q4 (Sweet Spot)\n(1.47 J/t, 73.2%)", (-106, 20)),
    ("Phi-3.5-mini", "GGUF_Q8_0",   "Phi-3.5 Q8\n(2.11 J/t, 74.8%)", (14, -14)),
    ("Phi-3.5-mini", "4-bit_NF4",   "Phi-3.5 NF4\n(3.49 J/t, 77.6%)", (10, 11)),
    ("Phi-3.5-mini", "FP16",        "Phi-3.5 FP16 (VRAM Cliff)\n(21.21 J/t, 82.4%)", (-136, -24)),
    ("Qwen2.5-3B",   "8-bit",       "bnb 8-bit Energy Trap\n(6.9–10.7 J/t)", (-92, -38)),
]
for mod, prec, text, offset in annots_f1:
    sub = master_df[(master_df["Model_Short"] == mod) & (master_df["Precision"] == prec)]
    if len(sub) == 0:
        continue
    row = sub.iloc[0]
    ax1.annotate(
        text, xy=(row["Joules_Mean"], row["GSM8K_%"]),
        xytext=offset, textcoords="offset points",
        fontsize=7.6, fontweight="bold" if any(k in text for k in ("Sweet", "Cliff", "Trap")) else "normal",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cccccc", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.75),
        zorder=6,
    )

ax1.set_xscale("log")
ax1.set_xticks([0.7, 1.0, 1.5, 2, 3, 5, 8, 12, 20])
ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax1.set_xlim(0.58, 28)
ax1.set_ylim(35, 89)
ax1.set_xlabel("Energy per Token (Joules/tok, Log Scale)  ← Lower is Better")
ax1.set_ylabel("GSM8K Accuracy (%, Flexible-Extract, n = 250)  ↑ Better")
ax1.set_title("(a) 4-Model Energy–Accuracy Pareto Frontier (RTX 4070)")
ax1.grid(True, which="both", linestyle=":", alpha=0.45)

c_handles = [mlines.Line2D([], [], color=MODEL_COLORS[m], marker="o", linestyle="None", markersize=7.2, label=m) for m in MODEL_ORDER]
s_handles = [mlines.Line2D([], [], color="#444444", marker=PREC_MARKERS[p], linestyle="None", markersize=7.0, label=PREC_LABELS[p]) for p in PREC_ORDER]
s_handles.append(mlines.Line2D([], [], color="#333333", linestyle="--", lw=1.4, label="Pareto Frontier"))
leg1 = ax1.legend(handles=c_handles, title="Model Family", loc="lower right", bbox_to_anchor=(0.99, 0.36), frameon=True, fontsize=7.4, title_fontsize=8.0)
ax1.add_artist(leg1)
ax1.legend(handles=s_handles, title="Precision / Runtime", loc="lower right", bbox_to_anchor=(0.99, 0.01), frameon=True, fontsize=7.2, title_fontsize=8.0)

# Panel B: Grouped Bar Chart Across All 4 Models x 5 Precisions
x = np.arange(len(PREC_ORDER))
w = 0.20
for idx_m, mod in enumerate(MODEL_ORDER):
    sub = master_df[master_df["Model_Short"] == mod].set_index("Precision").loc[PREC_ORDER]
    pos = x + (idx_m - 1.5) * w
    bars = ax2.bar(
        pos, sub["Joules_Mean"], w * 0.92, yerr=sub["Joules_SD"], capsize=2.2,
        label=mod, color=MODEL_COLORS[mod], edgecolor="white", linewidth=0.5, alpha=0.92,
    )
    for bar, sd in zip(bars, sub["Joules_SD"]):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2, h + sd + 0.25, f"{h:.2f}",
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", rotation=90, color="#222222",
        )

ax2.set_xticks(x)
ax2.set_xticklabels(["FP16\n(HF)", "8-bit\n(bnb)", "4-bit NF4\n(bnb)", "GGUF Q8_0\n(Ollama)", "GGUF Q4_K_M\n(Ollama)"], fontsize=8.4)
ax2.set_ylabel("Energy per Token (Joules/tok)")
ax2.set_ylim(0, master_df["Joules_Mean"].max() * 1.24)
ax2.set_title("(b) Per-Token Energy Across 4 Models & 5 Runtimes (RTX 4070)")
ax2.grid(axis="y", linestyle=":", alpha=0.45)
ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

plt.tight_layout()
save_fig(fig1, "fig1_pareto_energy")
plt.close(fig1)

# =====================================================================
# FIGURE 2: 8 GB VRAM Cliff & Multi-Trial Repeatability
# =====================================================================
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.12, 1.0]})

# Panel A: Memory Footprint vs. Decoding Throughput (Log Y to show 4 -> 160 tok/s clearly)
ax1.axvspan(6.5, 8.0, color="#ffcccc", alpha=0.42, label="OS + KV Cache Headroom Zone")
ax1.axvline(8.0, color="#b71c1c", linestyle="--", linewidth=1.6, label="8.0 GB Physical VRAM Ceiling")

for _, r in master_df.iterrows():
    ax1.errorbar(
        r["VRAM_GB"], r["Throughput_Mean"], yerr=r["Throughput_SD"],
        fmt=PREC_MARKERS[r["Precision"]], color=MODEL_COLORS[r["Model_Short"]],
        markersize=8.2, markeredgecolor="black", markeredgewidth=0.65,
        elinewidth=0.9, capsize=2.2, alpha=0.92, zorder=4,
    )

annots_f2 = [
    ("SmolLM2-1.7B", "GGUF_Q4_K_M", "SmolLM2 Q4\n(159.5 tok/s)", (16, -6)),
    ("Qwen2.5-3B",   "GGUF_Q4_K_M", "Qwen2.5 / Llama3.2 Q4\n(96–99 tok/s)", (18, 6)),
    ("Phi-3.5-mini", "GGUF_Q4_K_M", "Phi-3.5 Q4\n(84.9 tok/s)", (18, -14)),
    ("Phi-3.5-mini", "FP16",        "Phi-3.5 FP16 (VRAM Cliff)\n7.12 GB → 4.17 tok/s", (-118, 16)),
    ("Qwen2.5-3B",   "FP16",        "Qwen2.5 FP16\n(5.75 GB, 23.5 tok/s)", (-96, 14)),
    ("Llama-3.2-3B", "8-bit",       "bnb 8-bit Stall\n(5.4–7.4 tok/s)", (18, -12)),
]
for mod, prec, text, offset in annots_f2:
    sub = master_df[(master_df["Model_Short"] == mod) & (master_df["Precision"] == prec)]
    if len(sub) == 0:
        continue
    row = sub.iloc[0]
    ax1.annotate(
        text, xy=(row["VRAM_GB"], row["Throughput_Mean"]),
        xytext=offset, textcoords="offset points",
        fontsize=7.6, fontweight="bold" if "Cliff" in text or "Stall" in text else "normal",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.75),
        zorder=6,
    )

ax1.set_yscale("log")
ax1.set_yticks([4, 8, 15, 30, 60, 100, 160])
ax1.get_yaxis().set_major_formatter(plt.ScalarFormatter())
ax1.set_xlim(0.5, 8.4)
ax1.set_ylim(3.2, 220)
ax1.set_xlabel("Model Weight / File Footprint (GB)")
ax1.set_ylabel("Decoding Throughput (tok/s, Log Scale)  ↑ Faster")
ax1.set_title("(a) Memory Footprint vs. Throughput on 8 GB RTX 4070")
ax1.grid(True, which="both", linestyle=":", alpha=0.45)

h_f2 = [
    Patch(facecolor="#ffcccc", alpha=0.55, label="OS + KV Cache Zone"),
    mlines.Line2D([], [], color="#b71c1c", linestyle="--", lw=1.5, label="8.0 GB VRAM Limit"),
    mlines.Line2D([], [], color="#444444", marker="D", linestyle="None", markersize=6.5, label="◆ GGUF Q4  ▲ Q8"),
    mlines.Line2D([], [], color="#444444", marker="o", linestyle="None", markersize=6.5, label="● FP16  ✖ 8b  ■ NF4"),
]
ax1.legend(handles=h_f2, loc="upper right", fontsize=7.4, frameon=True)

# Panel B: Trial-to-Trial Energy Stability (Trials 1 -> 2 -> 3)
tracked_configs = [
    ("Phi-3.5-mini", "FP16",        "#d62728", "s", "-",  "Phi-3.5 FP16 (VRAM Cliff)"),
    ("Qwen2.5-3B",   "8-bit",       "#ff7f0e", "X", "--", "Qwen2.5 8-bit (bnb trap)"),
    ("Llama-3.2-3B", "8-bit",       "#2ca02c", "X", "-.", "Llama-3.2 8-bit (bnb trap)"),
    ("Qwen2.5-3B",   "FP16",        "#1f77b4", "o", "-",  "Qwen2.5 FP16 (VRAM-resident)"),
    ("Phi-3.5-mini", "GGUF_Q4_K_M", "#9467bd", "D", "-",  "Phi-3.5 GGUF_Q4_K_M"),
    ("SmolLM2-1.7B", "GGUF_Q4_K_M", "#17becf", "D", ":",  "SmolLM2 GGUF_Q4_K_M"),
]
for m_name, prec, col, mk, ls, lbl in tracked_configs:
    sub = trials_df[(trials_df["Model_Short"] == m_name) & (trials_df["Precision"] == prec)].sort_values("Trial")
    if len(sub) > 0:
        ax2.plot(sub["Trial"], sub["Joules_per_Token"], color=col, marker=mk, linestyle=ls, lw=2.0, markersize=7, label=lbl)

ax2.set_title("(b) Trial-to-Trial Energy Stability Across 3 Runs (15 s Cooldown)")
ax2.set_xlabel("Consecutive Profiling Trial")
ax2.set_ylabel("Measured Energy per Token (Joules/tok)")
ax2.set_xticks([1, 2, 3])
ax2.set_xticklabels(["Trial 1", "Trial 2", "Trial 3"])
ax2.set_ylim(0, max(25.5, trials_df["Joules_per_Token"].max() * 1.15))
ax2.grid(True, linestyle=":", alpha=0.45)
ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), fontsize=7.6, frameon=True)

plt.tight_layout()
save_fig(fig2, "fig2_vram_cliff_stability")
plt.close(fig2)

# =====================================================================
# FIGURE 3: U.S. Data-Center Scale Impact (1B Queries, PUE=1.20)
# =====================================================================
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.4), gridspec_kw={"width_ratios": [1.08, 1.05]})

x = np.arange(len(PREC_ORDER))
w = 0.20

# Panel A: Total MWh & tCO2e per 1B Queries
for idx_m, mod in enumerate(MODEL_ORDER):
    sub = extrap_df[extrap_df["Model"] == mod].set_index("Precision").loc[PREC_ORDER]
    pos = x + (idx_m - 1.5) * w
    bars = ax1.bar(
        pos, sub["MWh_per_1B"], w * 0.92, yerr=sub["MWh_SD"], capsize=2.0,
        label=mod, color=MODEL_COLORS[mod], edgecolor="white", linewidth=0.5, alpha=0.92,
    )
    for bar, sd in zip(bars, sub["MWh_SD"]):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2, h + sd + 22, f"{h:,.0f}",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", rotation=90, color="#222222",
        )

ymax = extrap_df["MWh_per_1B"].max() * 1.24
ax1.set_ylim(0, ymax)
ax1.set_xticks(x)
ax1.set_xticklabels(["FP16", "8-bit\n(bnb)", "4-bit NF4\n(bnb)", "GGUF\nQ8_0", "GGUF\nQ4_K_M"], fontsize=8.4)
ax1.set_ylabel("Electricity Demand (MWh per 1B Queries)")
ax1.set_title("(a) Electricity & Carbon per 1B Queries (PUE=1.20, 0.341 kg/kWh)")
ax1.grid(axis="y", linestyle=":", alpha=0.45)
ax1.legend(loc="upper right", fontsize=7.8, frameon=True)

ax1_r = ax1.twinx()
ax1_r.spines["top"].set_visible(False)
ax1_r.set_ylim(0, ymax * US_GRID)
ax1_r.set_ylabel("Carbon Emissions (Metric Tons CO₂e)")

# Panel B: Net Electricity & Carbon Saved vs FP16
quant_only = ["8-bit", "4-bit_NF4", "GGUF_Q8_0", "GGUF_Q4_K_M"]
xq = np.arange(len(quant_only))

for idx_m, mod in enumerate(MODEL_ORDER):
    sub = extrap_df[extrap_df["Model"] == mod].set_index("Precision")
    fp16_val = sub.loc["FP16", "MWh_per_1B"]
    saved = [fp16_val - sub.loc[p, "MWh_per_1B"] for p in quant_only]
    pos = xq + (idx_m - 1.5) * w
    bars = ax2.bar(pos, saved, w * 0.92, label=mod, color=MODEL_COLORS[mod], edgecolor="white", linewidth=0.5, alpha=0.92)
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 22 if h >= 0 else -22
        sign = "+" if h > 0 else ""
        ax2.text(
            bar.get_x() + bar.get_width() / 2, h + dy, f"{sign}{h:,.0f}",
            ha="center", va=va, fontsize=6.4, fontweight="bold", rotation=90, color="#222222",
        )

ax2.axhline(0, color="#222222", linewidth=1.0)
ymin_s, ymax_s = -750, 2080
ax2.set_ylim(ymin_s, ymax_s)
ax2.set_xticks(xq)
ax2.set_xticklabels(["8-bit\n(bnb)", "4-bit NF4\n(bnb)", "GGUF\nQ8_0", "GGUF\nQ4_K_M"], fontsize=8.4)
ax2.set_ylabel("Net Electricity Saved vs. FP16 (MWh)")
ax2.set_title("(b) Net Energy & Carbon Avoided vs. FP16 (Negative = Penalty)")
ax2.grid(axis="y", linestyle=":", alpha=0.45)
ax2.legend(loc="upper left", fontsize=7.8, frameon=True)

ax2_r = ax2.twinx()
ax2_r.spines["top"].set_visible(False)
ax2_r.set_ylim(ymin_s * US_GRID, ymax_s * US_GRID)
ax2_r.set_ylabel("Net Carbon Avoided (Metric Tons CO₂e)")

plt.tight_layout()
save_fig(fig3, "fig3_datacenter_impact")
plt.close(fig3)

# =====================================================================
# FIGURE 4: 4-Machine Cross-Hardware Replication & Race-to-Idle Plane
# =====================================================================
fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.7), gridspec_kw={"width_ratios": [1.14, 1.08]})

delta_col = "Energy_vs_FP16_%" if "Energy_vs_FP16_%" in master4_df.columns else "Delta_Energy_Pct"

gpus = [
    ("rtx4070",   "TUF F15 — RTX 4070 (32 GB)",       "#1976d2"),
    ("peer_gpu",  "Zephyrus M16 — RTX 4070 (16 GB)",  "#8e24aa"),
    ("dell_7740", "Precision 7740 — Quadro RTX 4000", "#2e7d32"),
]

# Panel A: 3-GPU Replication of bnb 8-bit vs GGUF_Q4_K_M (% Delta vs FP16)
xm = np.arange(len(MODEL_ORDER))
wg = 0.24

for idx_g, (gid, glbl, gcol) in enumerate(gpus):
    sub8 = master4_df[(master4_df["Machine_ID"] == gid) & (master4_df["Precision"] == "8-bit")].set_index("Model_Short").loc[MODEL_ORDER]
    sub4 = master4_df[(master4_df["Machine_ID"] == gid) & (master4_df["Precision"] == "GGUF_Q4_K_M")].set_index("Model_Short").loc[MODEL_ORDER]
    pos = xm + (idx_g - 1) * wg

    ax1.bar(pos, sub8[delta_col], wg * 0.92, color=gcol, edgecolor="white", linewidth=0.5, alpha=0.92)
    ax1.bar(pos, sub4[delta_col], wg * 0.92, color=gcol, edgecolor="white", linewidth=0.5, hatch="///", alpha=0.50)

    for j, (v8, v4) in enumerate(zip(sub8[delta_col], sub4[delta_col])):
        if v8 >= 0:
            ax1.text(pos[j], v8 + 4, f"+{v8:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=gcol)
        else:
            ax1.text(pos[j], v8 + 4, f"{v8:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="white")
        ax1.text(pos[j], v4 - 4, f"{v4:.0f}%", ha="center", va="top", fontsize=6.8, fontweight="bold", color=gcol)

ax1.axhline(0, color="#222222", linewidth=1.0)
ax1.set_xticks(xm)
ax1.set_xticklabels(SHORT_MODELS, fontsize=8.5)
ax1.set_ylabel("Energy Change vs. FP16 Baseline (%)")
ax1.set_ylim(-112, 228)
ax1.set_title("(a) 3-GPU Replication: bnb 8-bit (Solid) vs. GGUF Q4 (Hatched)")
ax1.grid(axis="y", linestyle=":", alpha=0.45)

leg_h = [Patch(facecolor=c, label=l) for _, l, c in gpus]
leg_h.append(Patch(facecolor="#777777", label="Solid = bnb 8-bit  |  Hatched = GGUF Q4_K_M", hatch="///", alpha=0.55))
ax1.legend(handles=leg_h, loc="upper right", fontsize=7.5, frameon=True)

ax1.annotate("8-bit Penalty Replicates\non All 3 GPUs (+20% to +195%)",
             xy=(1.24, 195), xytext=(1.55, 134), fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.22", fc="#ffebee", ec="#ef9a9a", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#c62828", lw=0.85))
ax1.annotate("8 GB VRAM Cliff\n-91.3% to -93.4% Saved\non GGUF Q4_K_M",
             xy=(3.0, -4), xytext=(2.42, 36), fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.22", fc="#e8f5e9", ec="#a5d6a7", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=0.9))

# Panel B: 4-Machine Race-to-Idle Iso-Energy Plane (Log-Log)
thr_grid = np.logspace(np.log10(5), np.log10(235), 200)
iso_specs = [(0.75, 178, 134), (1.0, 156, 156), (1.5, 125, 188), (2.0, 96, 192), (3.0, 66, 198), (4.0, 50, 200)]
for j_iso, lx, ly in iso_specs:
    p_iso = j_iso * thr_grid
    mask = (p_iso >= 14) & (p_iso <= 255)
    ax2.plot(thr_grid[mask], p_iso[mask], linestyle="--", color="#999999", lw=0.85, alpha=0.58, zorder=1)
    ax2.text(lx, ly, f"{j_iso:g} J/t", fontsize=7.2, color="#666666", rotation=36, ha="center", va="bottom")

model_mk = {"SmolLM2-1.7B": "o", "Qwen2.5-3B": "s", "Llama-3.2-3B": "^", "Phi-3.5-mini": "D"}
mach_style = {
    "peer_gpu":  ("#8e24aa", "#4a148c", 5),
    "rtx4070":   ("#1976d2", "#0d47a1", 4),
    "dell_7740": ("#2e7d32", "#1b5e20", 4),
    "dell_cpu":  ("#ef6c00", "#bf360c", 4),
}

gg_all = master4_df[master4_df["Precision"].isin(["GGUF_Q8_0", "GGUF_Q4_K_M"])]
for _, r in gg_all.iterrows():
    mk = model_mk[r["Model_Short"]]
    is_q4 = r["Precision"] == "GGUF_Q4_K_M"
    fc, ec, zo = mach_style[r["Machine_ID"]]
    ax2.scatter(
        r["Throughput_Mean"], r["True_Tot_W"], marker=mk,
        s=76 if is_q4 else 54,
        color=fc if is_q4 else "white", edgecolor=ec, linewidth=1.25, alpha=0.88, zorder=zo,
    )

ax2.annotate("Turing Q4000 (~168 W)\n67–184 tok/s | 0.92–2.52 J/t",
             xy=(81.1, 168.3), xytext=(6.2, 168), fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.22", fc="#e8f5e9", ec="#66bb6a", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=0.9))
ax2.annotate("Both Ada RTX 4070 Laptops (~116 W)\n55–163 tok/s | 0.72–2.11 J/t\n(F15 & Zephyrus M16 within 3.8%)",
             xy=(99.0, 120.5), xytext=(12, 74), fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.24", fc="#ede7f6", ec="#9575cd", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#4a148c", lw=0.9))
ax2.annotate("Dell Pro 16 CPU (~26 W)\n6.7–14.7 tok/s | 1.72–3.76 J/t",
             xy=(10.9, 27.5), xytext=(6.0, 44), fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.22", fc="#fff3e0", ec="#ffb74d", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#bf360c", lw=0.9))

ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xticks([6, 10, 20, 40, 80, 160])
ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax2.set_yticks([20, 30, 50, 80, 120, 180])
ax2.get_yaxis().set_major_formatter(plt.ScalarFormatter())
ax2.set_xlim(5.2, 235)
ax2.set_ylim(14.5, 260)
ax2.set_xlabel("Decoding Throughput (tok/s, Log Scale)  → Faster")
ax2.set_ylabel("Time-Averaged System Power (Watts, Log Scale)")
ax2.set_title("(b) 4-Machine Race-to-Idle Iso-Energy Plane (204 Trials)")
ax2.grid(True, which="both", linestyle=":", alpha=0.35)

handles_b = [
    mlines.Line2D([], [], color="#8e24aa", marker="o", linestyle="None", markersize=6.4, label="Zephyrus M16 RTX 4070 (filled=Q4, hollow=Q8)"),
    mlines.Line2D([], [], color="#1976d2", marker="o", linestyle="None", markersize=6.4, label="TUF F15 RTX 4070 (filled=Q4, hollow=Q8)"),
    mlines.Line2D([], [], color="#2e7d32", marker="o", linestyle="None", markersize=6.4, label="Precision 7740 Q4000 (filled=Q4, hollow=Q8)"),
    mlines.Line2D([], [], color="#ef6c00", marker="o", linestyle="None", markersize=6.4, label="Dell Pro 16 CPU (filled=Q4, hollow=Q8)"),
    mlines.Line2D([], [], color="none", marker="None", linestyle="None", label="Shapes: ● Smol2  ■ Qwen2.5  ▲ Llama3.2  ◆ Phi3.5"),
]
ax2.legend(handles=handles_b, loc="lower right", fontsize=6.8, frameon=True, handletextpad=0.35)

plt.tight_layout()
save_fig(fig4, "fig4_cross_hardware_replication")
plt.close(fig4)

print(f"\nAll 4 camera-ready publication figures saved to: {FIG_DIR}")