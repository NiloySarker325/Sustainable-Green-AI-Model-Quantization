"""Confidence intervals and GPU-only comparison (Table 4). Run from the repository root."""
import numpy as np, pandas as pd
from scipy import stats
DIRS = {"TUF F15": "results_scaled", "Zephyrus M16": "results_machines/asus_rog_zephyrus_m16",
        "Precision 7740": "results_machines/dell_7740"}
MODELS = ["SmolLM2-1.7B", "Qwen2.5-3B", "Llama-3.2-3B", "Phi-3.5-mini"]
PAIRS = [("8-bit", "FP16"), ("4-bit_NF4", "FP16"), ("GGUF_Q8_0", "8-bit"), ("GGUF_Q4_K_M", "4-bit_NF4")]
for name, d in DIRS.items():
    t = pd.read_csv(f"{d}/energy_trials.csv"); e = pd.read_csv(f"{d}/emissions.csv")
    e["EJ"] = e.energy_consumed * 3.6e6
    def gpu(r):  # emissions.csv also holds superseded runs, so match on energy
        c = e[e.project_name == f"{r.Model_Short}_{r.Precision}_T{r.Trial}"]
        return c.loc[(c.EJ - r.Energy_Joules).abs().idxmin(), "gpu_energy"] * 3.6e6 / r.Total_Tokens
    t["gpu_J"] = t.apply(gpu, axis=1)
    for m in MODELS:
        for a, b in PAIRS:
            x, y = (t[(t.Model_Short == m) & (t.Precision == p)] for p in (a, b))
            ci = stats.ttest_ind(np.log(x.Joules_per_Token), np.log(y.Joules_per_Token), equal_var=False).confidence_interval()
            lo, hi = ((np.exp(v) - 1) * 100 for v in (ci.low, ci.high))
            print(f"{name:15}{m:14}{a:>12} vs {b:10} total 95% CI [{lo:+.1f}, {hi:+.1f}]  GPU only {(x.gpu_J.mean()/y.gpu_J.mean()-1)*100:+.1f}")
