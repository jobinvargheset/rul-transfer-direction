"""Exploratory extras promised in the design/deviation log (not in the Holm family):
(1) RQ5: Kendall's W of pair rankings of R across M1-M3 (N1), per block and pooled;
(2) DEV-1 age-only reference per pair: predict target RUL from cycle index and the SOURCE units' mean life (label-free on target).
Usage: RTD_OUT=kaggle_output/main_v2 python code/analysis_extra.py"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtd
from rtd import load_units, CAP
RES = os.path.join(rtd.OUT, "results"); ps = pd.read_csv(os.path.join(RES, "pair_summary.csv"))
out = {}

def kendall_w(M):  # rows = items (pairs), cols = raters (models)
    Rk = np.apply_along_axis(lambda c: pd.Series(c).rank().values, 0, M); n, m = Rk.shape
    S = ((Rk.sum(1) - m * (n + 1) / 2) ** 2).sum(); return 12 * S / (m ** 2 * (n ** 3 - n))
p = ps[ps.norm == "N1"].pivot_table(index=["src", "tgt"], columns="model", values="R")[["M1", "M2", "M3"]]
blk = p.index.get_level_values(0).str[:2]
out["kendall_W_N1"] = {"pooled": round(kendall_w(p.values), 3), "cmapss": round(kendall_w(p[blk == "FD"].values), 3),
                       "ncmapss": round(kendall_w(p[blk == "DS"].values), 3)}
out["spearman_between_models_N1"] = p.corr("spearman").round(3).to_dict()

rows = []
doms = sorted(set(ps.src))
U = {d: load_units(d) for d in doms}
for s in doms:
    fam = "cmapss" if s.startswith("FD") else "ncmapss"; cap = CAP[fam]
    life = np.mean([len(u["y"]) for u in U[s].values()])
    for t in doms:
        if t == s or t[:2] != s[:2]: continue
        y = np.concatenate([np.minimum(u["y"], cap) for u in U[t].values()])
        pr = np.concatenate([np.clip(life - 1 - np.arange(len(u["y"])), 0, cap) for u in U[t].values()])
        rows.append(dict(src=s, tgt=t, rmse_age=float(np.sqrt(np.mean((y - pr) ** 2)))))
a = pd.DataFrame(rows)
m = ps[(ps.norm == "N1") & ps.model.isin(["M1", "M2"])].pivot_table(index=["src", "tgt"], columns="model", values="rmse_st").reset_index()
a = a.merge(m, on=["src", "tgt"]); a["block"] = a.src.str[:2]
a["best_model"] = a[["M1", "M2"]].min(1); a["age_wins"] = a.rmse_age < a.best_model
out["age_reference"] = {b: dict(n=int(len(g)), age_beats_best_of_M1_M2=int(g.age_wins.sum()),
                                median_rmse_age=round(float(g.rmse_age.median()), 2), median_rmse_best=round(float(g.best_model.median()), 2))
                        for b, g in a.groupby("block")}
a.round(3).to_csv(os.path.join(RES, "age_reference_pairs.csv"), index=False)
json.dump(out, open(os.path.join(RES, "extra_results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
