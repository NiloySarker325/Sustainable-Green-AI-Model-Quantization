import os
import glob
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "results_scaled"
MACHINES_DIR = "results_machines"
EVAL_BASE = os.path.join(OUT_DIR, "eval_250")

MODEL_ORDER = ["SmolLM2-1.7B", "Qwen2.5-3B", "Llama-3.2-3B", "Phi-3.5-mini"]
PREC_ORDER = ["FP16", "8-bit", "4-bit_NF4", "GGUF_Q8_0", "GGUF_Q4_K_M"]
FOLDER_MAP = {
    "SmolLM2-1.7B": "smollm2",
    "Qwen2.5-3B": "qwen25",
    "Llama-3.2-3B": "llama32",
    "Phi-3.5-mini": "phi35",
}

MACHINES = [
    ("rtx4070",   "ASUS TUF Gaming F15 (RTX 4070, 32GB)",        OUT_DIR),
    ("peer_gpu",  "ASUS ROG Zephyrus M16 (RTX 4070, 16GB)",      os.path.join(MACHINES_DIR, "asus_rog_zephyrus_m16")),
    ("dell_7740", "Dell Precision 7740 (Quadro RTX 4000, 32GB)", os.path.join(MACHINES_DIR, "dell_7740")),
    ("dell_cpu",  "Dell Pro 16 (Core Ultra 5 235U CPU, 16GB)",   os.path.join(MACHINES_DIR, "dell_pro_16_cpu")),
]

# U.S. Data-Center Extrapolation Constants
QUERIES = 1_000_000_000
TOKENS_PER_QUERY = 256
PUE = 1.20
US_GRID_KG_CO2_PER_KWH = 0.341  # eGRID U.S. national average


def extract_gsm8k_metrics(folder):
    """Extract flexible-extract and strict-match GSM8K accuracy and SE from lm-eval JSON."""
    json_files = glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)
    if not json_files:
        print(f"[WARN] No eval JSON found in {folder}")
        return None, None, None, None
    latest_file = max(json_files, key=os.path.getmtime)
    with open(latest_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    res = data.get("results", data).get("gsm8k", {})

    def pull(prefix):
        for k, v in res.items():
            if k.startswith(prefix) and "stderr" not in k and isinstance(v, (int, float)):
                se_key = k.replace("exact_match", "exact_match_stderr")
                se_val = res.get(se_key)
                return round(v * 100.0, 2), (round(se_val * 100.0, 2) if isinstance(se_val, (int, float)) else None)
        return None, None

    flex_acc, flex_se = pull("exact_match,flexible-extract")
    strict_acc, strict_se = pull("exact_match,strict-match")
    if flex_acc is None:
        flex_acc, flex_se = pull("exact_match")
    return flex_acc, flex_se, strict_acc, strict_se


def aggregate_machine(machine_id, machine_label, folder):
    """Load energy_trials.csv + deduplicated emissions.csv for one laptop and aggregate."""
    trials_path = os.path.join(folder, "energy_trials.csv")
    emissions_path = os.path.join(folder, "emissions.csv")
    if not os.path.exists(trials_path):
        print(f"[SKIP] Missing {trials_path}")
        return None

    df_t = pd.read_csv(trials_path)
    df_t["project_name"] = df_t["Model_Short"] + "_" + df_t["Precision"] + "_T" + df_t["Trial"].astype(str)

    if os.path.exists(emissions_path):
        df_e = pd.read_csv(emissions_path).drop_duplicates(subset=["project_name"], keep="last").copy()
        cols_e = [
            "project_name", "duration", "energy_consumed",
            "cpu_energy", "gpu_energy", "ram_energy",
            "cpu_utilization_percent", "gpu_utilization_percent",
        ]
        cols_e = [c for c in cols_e if c in df_e.columns]
        m = df_t.merge(df_e[cols_e], on="project_name", how="left")
        m["True_Tot_W"] = m["energy_consumed"] * 3_600_000 / m["duration"]
        m["True_GPU_W"] = m.get("gpu_energy", 0.0).fillna(0.0) * 3_600_000 / m["duration"]
        m["True_CPU_W"] = m.get("cpu_energy", 0.0).fillna(0.0) * 3_600_000 / m["duration"]
        m["True_RAM_W"] = m.get("ram_energy", 0.0).fillna(0.0) * 3_600_000 / m["duration"]
        m["GPU_Share_Pct"] = 100.0 * m.get("gpu_energy", 0.0).fillna(0.0) / m["energy_consumed"]
        if "gpu_utilization_percent" not in m.columns:
            m["gpu_utilization_percent"] = 0.0
    else:
        m = df_t.copy()
        m["True_Tot_W"] = m["Energy_Joules"] / m["Time_s"]
        m["True_GPU_W"] = np.nan
        m["True_CPU_W"] = np.nan
        m["True_RAM_W"] = np.nan
        m["GPU_Share_Pct"] = np.nan
        m["gpu_utilization_percent"] = np.nan

    agg = m.groupby(["Model_Short", "Precision"], as_index=False).agg(
        Trials=("Trial", "count"),
        Tokens_Mean=("Total_Tokens", "mean"),
        Time_s_Mean=("Time_s", "mean"),
        VRAM_GB=("VRAM_GB", "mean"),
        Throughput_Mean=("Throughput_tok_s", "mean"),
        Throughput_SD=("Throughput_tok_s", "std"),
        Joules_Mean=("Joules_per_Token", "mean"),
        Joules_SD=("Joules_per_Token", "std"),
        CO2_Mean_g=("CO2_g", "mean"),
        CO2_SD_g=("CO2_g", "std"),
        True_Tot_W=("True_Tot_W", "mean"),
        True_GPU_W=("True_GPU_W", "mean"),
        True_CPU_W=("True_CPU_W", "mean"),
        True_RAM_W=("True_RAM_W", "mean"),
        GPU_Share_Pct=("GPU_Share_Pct", "mean"),
        GPU_Util_Pct=("gpu_utilization_percent", "mean"),
    )
    agg["CV_Pct"] = 100.0 * agg["Joules_SD"] / agg["Joules_Mean"]

    agg["Model_Short"] = pd.Categorical(agg["Model_Short"], categories=MODEL_ORDER, ordered=True)
    agg["Precision"] = pd.Categorical(agg["Precision"], categories=PREC_ORDER, ordered=True)
    agg = agg.sort_values(["Model_Short", "Precision"]).reset_index(drop=True)

    # % Energy Change vs FP16 (where FP16 exists)
    fp16_map = agg[agg["Precision"] == "FP16"].set_index("Model_Short")["Joules_Mean"].to_dict()
    agg["Energy_vs_FP16_%"] = agg.apply(
        lambda r: round((r["Joules_Mean"] - fp16_map[r["Model_Short"]]) / fp16_map[r["Model_Short"]] * 100.0, 2)
        if r["Model_Short"] in fp16_map else np.nan,
        axis=1,
    )

    agg["Machine_ID"] = machine_id
    agg["Machine"] = machine_label
    return agg


def mark_pareto_frontier(df, energy_col="Joules_Mean", acc_col="GSM8K_%"):
    """Identify non-dominated configurations (lower energy, higher accuracy)."""
    pareto = []
    for _, r in df.iterrows():
        if pd.isna(r[acc_col]):
            pareto.append(False)
            continue
        dominated = (
            (df[energy_col] <= r[energy_col])
            & (df[acc_col] >= r[acc_col])
            & ((df[energy_col] < r[energy_col]) | (df[acc_col] > r[acc_col]))
        ).any()
        pareto.append(not dominated)
    return pareto


def main():
    # --- 1. Primary Testbed (ASUS TUF F15) + GSM8K (n=250) ---
    f15 = aggregate_machine("rtx4070", "ASUS TUF Gaming F15 (RTX 4070, 32GB)", OUT_DIR)
    if f15 is None:
        raise FileNotFoundError("Could not find results_scaled/energy_trials.csv")

    flex_accs, flex_ses, strict_accs, strict_ses = [], [], [], []
    for _, row in f15.iterrows():
        eval_dir = os.path.join(EVAL_BASE, FOLDER_MAP[row["Model_Short"]], row["Precision"])
        fa, fse, sa, sse = extract_gsm8k_metrics(eval_dir)
        flex_accs.append(fa)
        flex_ses.append(fse)
        strict_accs.append(sa)
        strict_ses.append(sse)

    f15["GSM8K_%"] = flex_accs
    f15["GSM8K_Stderr_%"] = flex_ses
    f15["GSM8K_Strict_%"] = strict_accs
    f15["GSM8K_Strict_Stderr_%"] = strict_ses
    f15["Acc_per_Joule"] = f15["GSM8K_%"] / f15["Joules_Mean"]
    f15["Pareto_Optimal"] = mark_pareto_frontier(f15)

    master_csv = os.path.join(OUT_DIR, "master_scaled_benchmark.csv")
    f15.round(4).to_csv(master_csv, index=False)

    print("\n=== PRIMARY 20-CONFIG BENCHMARK — ASUS TUF F15 (3-Trial Energy ± SD | GSM8K n=250) ===")
    show_cols = [
        "Model_Short", "Precision", "VRAM_GB", "Throughput_Mean", "Joules_Mean",
        "Joules_SD", "CV_Pct", "Energy_vs_FP16_%", "GSM8K_%", "GSM8K_Stderr_%", "Pareto_Optimal",
    ]
    print(f15[show_cols].round(2).to_string(index=False))

    # --- 2. U.S. Data-Center Scale Extrapolation (1B Queries, PUE=1.20) ---
    total_tokens = QUERIES * TOKENS_PER_QUERY
    extrap_rows = []
    for _, row in f15.iterrows():
        mwh = (row["Joules_Mean"] * total_tokens / 3_600_000_000) * PUE
        mwh_sd = (row["Joules_SD"] * total_tokens / 3_600_000_000) * PUE
        co2_tons = mwh * US_GRID_KG_CO2_PER_KWH
        co2_sd = mwh_sd * US_GRID_KG_CO2_PER_KWH
        extrap_rows.append({
            "Model": row["Model_Short"],
            "Precision": row["Precision"],
            "Joules_Mean": round(row["Joules_Mean"], 4),
            "MWh_per_1B": round(mwh, 1),
            "MWh_SD": round(mwh_sd, 1),
            "Metric_Tons_CO2e": round(co2_tons, 1),
            "Metric_Tons_CO2e_SD": round(co2_sd, 1),
        })

    extrap_df = pd.DataFrame(extrap_rows)
    extrap_csv = os.path.join(OUT_DIR, "datacenter_extrapolation_scaled.csv")
    extrap_df.to_csv(extrap_csv, index=False)

    print("\n=== U.S. DATA-CENTER EXTRAPOLATION (1B Queries @ 256 tok/query, PUE=1.20, eGRID=0.341 kg/kWh) ===")
    print(extrap_df.to_string(index=False))

    print("\n=== HEADLINE SAVINGS VS. FP16 (PER 1B QUERIES, PUE=1.20) ===")
    for model_name in MODEL_ORDER:
        sub = extrap_df[extrap_df["Model"] == model_name].set_index("Precision")
        fp16_mwh, fp16_co2 = sub.loc["FP16", "MWh_per_1B"], sub.loc["FP16", "Metric_Tons_CO2e"]
        for target in ["8-bit", "GGUF_Q8_0", "GGUF_Q4_K_M"]:
            saved_mwh = fp16_mwh - sub.loc[target, "MWh_per_1B"]
            saved_co2 = fp16_co2 - sub.loc[target, "Metric_Tons_CO2e"]
            print(f"  {model_name:12s} (FP16 -> {target:11s}): {saved_mwh:+8.1f} MWh | {saved_co2:+7.1f} tCO2e")

    # --- 3. Multi-Machine Aggregation (All 4 Laptops, 204 Trials) ---
    gsm8k_lookup = f15[["Model_Short", "Precision", "GSM8K_%", "GSM8K_Stderr_%"]].copy()
    machine_dfs = []
    for mid, mlabel, mfolder in MACHINES:
        mdf = f15.copy() if mid == "rtx4070" else aggregate_machine(mid, mlabel, mfolder)
        if mdf is not None:
            if "GSM8K_%" not in mdf.columns:
                mdf = mdf.merge(gsm8k_lookup, on=["Model_Short", "Precision"], how="left")
            mdf["MWh_per_1B_PUE120"] = (mdf["Joules_Mean"] * total_tokens / 3_600_000_000) * PUE
            mdf["tCO2e_per_1B_PUE120"] = mdf["MWh_per_1B_PUE120"] * US_GRID_KG_CO2_PER_KWH
            machine_dfs.append(mdf)

    master4 = pd.concat(machine_dfs, ignore_index=True)
    master4_csv = os.path.join(OUT_DIR, "master_4machines_benchmark.csv")
    master4.round(4).to_csv(master4_csv, index=False)
    total_trials = int(master4["Trials"].sum())
    print(f"\n=== 4-MACHINE MASTER BENCHMARK SAVED ({len(master4)} configs, {total_trials} trials) -> {master4_csv} ===")

    # Print Cross-GPU Rank Correlations
    gpu_ids = [m for m in ["rtx4070", "peer_gpu", "dell_7740"] if m in master4["Machine_ID"].unique()]
    if len(gpu_ids) >= 2:
        piv = master4[master4["Machine_ID"].isin(gpu_ids)].pivot(
            index=["Model_Short", "Precision"], columns="Machine_ID", values="Joules_Mean"
        ).dropna()
        print("\n=== CROSS-GPU ENERGY CORRELATIONS (20 LOCKED CONFIGS) ===")
        for i in range(len(gpu_ids)):
            for j in range(i + 1, len(gpu_ids)):
                a, b = gpu_ids[i], gpu_ids[j]
                r_val = piv[a].corr(piv[b])
                rho_val = piv[a].corr(piv[b], method="spearman")
                print(f"  {a:10s} vs {b:10s} | Pearson r = {r_val:.4f} | Spearman rho = {rho_val:.4f}")

    # --- 4. Quick Overview Chart (final_scaled_tradeoff.png) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))
    colors = {
        "SmolLM2-1.7B": "#1f77b4",
        "Qwen2.5-3B": "#ff7f0e",
        "Llama-3.2-3B": "#2ca02c",
        "Phi-3.5-mini": "#d62728",
    }
    markers = {"FP16": "o", "8-bit": "X", "4-bit_NF4": "s", "GGUF_Q8_0": "^", "GGUF_Q4_K_M": "D"}

    pareto_df = f15[f15["Pareto_Optimal"]].sort_values("Joules_Mean")
    ax1.plot(pareto_df["Joules_Mean"], pareto_df["GSM8K_%"], "--", color="#333333", lw=1.4, zorder=2)
    for _, r in f15.iterrows():
        ax1.errorbar(
            r["Joules_Mean"], r["GSM8K_%"], xerr=r["Joules_SD"], yerr=r["GSM8K_Stderr_%"],
            fmt=markers[r["Precision"]], color=colors[r["Model_Short"]],
            markersize=8.5 if r["Pareto_Optimal"] else 6.8,
            markeredgecolor="black" if r["Pareto_Optimal"] else "white",
            capsize=2.5, elinewidth=0.9, zorder=4,
        )
    ax1.set_xscale("log")
    ax1.set_xticks([0.7, 1, 1.5, 2, 3, 5, 8, 12, 20])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlabel("Energy per Token (Joules/tok, Log Scale)")
    ax1.set_ylabel("GSM8K Accuracy (%, n=250)")
    ax1.set_title("4-Model Energy–Accuracy Pareto Frontier (ASUS TUF F15)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)

    x = np.arange(len(PREC_ORDER))
    w = 0.20
    for idx_m, mod in enumerate(MODEL_ORDER):
        sub = f15[f15["Model_Short"] == mod].set_index("Precision").loc[PREC_ORDER]
        ax2.bar(
            x + (idx_m - 1.5) * w, sub["Joules_Mean"], w * 0.92,
            yerr=sub["Joules_SD"], capsize=2.2, label=mod, color=colors[mod], edgecolor="white",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(PREC_ORDER, rotation=15)
    ax2.set_ylabel("Energy per Token (Joules/tok)")
    ax2.set_title("Energy per Token by Runtime & Model Family (ASUS TUF F15)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend()

    plt.tight_layout()
    chart_path = os.path.join(OUT_DIR, "final_scaled_tradeoff.png")
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved overview chart to {chart_path}")
    print("Next step: run `python generate_paper_figures.py` to export all 4 camera-ready PDF/PNG figures.")


if __name__ == "__main__":
    main()