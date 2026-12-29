"""Recompute the numbers quoted in manuscript/Manuscript_draft.md from the result files and check each appears in the text."""
import json, os, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
R = "kaggle_output/main_v2/results/"; E = "kaggle_output/e1_v1/results/"
t = open("manuscript/Manuscript_draft.md", encoding="utf-8").read()
h = pd.read_csv(R + "h2h4_pairs.csv"); hr = json.load(open(R + "h2h4_results.json")) if os.path.exists(R + "h2h4_results.json") else {}
h1 = json.load(open(R + "h1_results.json")); e1 = json.load(open(E + "e1_results.json"))
f = lambda x, d=2: f"{x:.{d}f}"
checks = {
 "H1 T": f(h1["primary"]["T"]),
 "C-MAPSS median Rbar": f(h[h.block == "cmapss"].R.median()),
 "N-CMAPSS median Rbar": f(h[h.block == "ncmapss"].R.median()),
 "N-CMAPSS R<0 count": f"{(h[h.block=='ncmapss'].R < 0).sum()} of 72",
 "rho D6": f(spearmanr(h.D6, h.R)[0]), "rho D2": f(spearmanr(h.D2, h.R)[0]),
 "rho D1": f(spearmanr(h.D1, h.R)[0]).replace("-", "−"), "rho D3": f(spearmanr(h.D3, h.R)[0]),
 "risky count": "Eleven of the 84" if (h.R > np.log(2)).sum() == 11 else "MISMATCH",
 "LOTO within C": f(spearmanr(h[h.block=='cmapss'].pred_loto_full, h[h.block=='cmapss'].R)[0]),
 "LOTO within N": f(spearmanr(h[h.block=='ncmapss'].pred_loto_full, h[h.block=='ncmapss'].R)[0]),
 "E1 M1 C->N": f(e1["per_model"][0]["mean_R_C_to_N"]), "E1 M2 C->N": f(e1["per_model"][1]["mean_R_C_to_N"]),
 "E1 M1 N->C": f(e1["per_model"][0]["mean_R_N_to_C"]), "E1 M2 N->C": f(e1["per_model"][1]["mean_R_N_to_C"]),
}
for blk, g in h.groupby("block"):
    X = pd.get_dummies(g[["src", "tgt"]], drop_first=True).astype(float); X.insert(0, "c", 1.0)
    res = g.R.values - X.values @ np.linalg.lstsq(X.values, g.R.values, rcond=None)[0]
    checks[f"additive R2 {blk}"] = f"{round(100*(1-res.var()/g.R.var()))} %"
bad = [(k, v) for k, v in checks.items() if v not in t]
for k, v in checks.items(): print(("OK  " if (k, v) not in bad else "MISS"), k, v)
sys.exit(1 if bad else 0)
