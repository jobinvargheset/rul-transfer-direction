"""E1 exploratory analysis (DEVIATIONS.md CLAR-3). Usage: python analysis_e1.py <e1 results dir> <main results dir>"""
import sys, os, json, itertools
import numpy as np, pandas as pd
from scipy import stats
E, M = sys.argv[1], sys.argv[2]
df = pd.read_csv(os.path.join(E, "e1_rmse_long.csv")); rng = np.random.default_rng(20261223)
cv = df[df.kind == "cv"][["tgt", "model", "seed", "rmse"]].rename(columns={"rmse": "tt"})
tr = df[df.kind == "tr"].merge(cv, on=["tgt", "model", "seed"]); tr["R"] = np.log(tr.rmse / tr.tt)
fam = lambda d: d[:2]
out = {"per_model": []}; As = []
for m in ["M1", "M2"]:
    s = tr[tr.model == m]; R = {(r.src, r.tgt, r.seed): r.R for r in s.itertuples()}
    cm = [d for d in sorted(set(s.src)) if d.startswith("FD")]; nc = [d for d in sorted(set(s.src)) if d.startswith("DS")]
    A = np.array([[R[(a, b, k)] - R[(b, a, k)] for k in range(5)] for a in cm for b in nc])   # A = R(C->N) - R(N->C)
    As.append(A); Rbar = s.groupby(["src", "tgt"]).R.mean()
    c2n = Rbar[[(a, b) for a in cm for b in nc]]; n2c = Rbar[[(b, a) for a in cm for b in nc]]
    out["per_model"].append(dict(model=m, n_pairs=len(A), mean_R_C_to_N=round(float(c2n.mean()), 3), mean_R_N_to_C=round(float(n2c.mean()), 3),
                                 mean_A=round(float(A.mean()), 3), share_A_pos=round(float((A.mean(1) > 0).mean()), 3),
                                 wilcoxon_p_meanA=float(stats.wilcoxon(A.mean(1)).pvalue),
                                 within_C_meanR=round(float(Rbar[[(a, b) for a in cm for b in cm if a != b]].mean()), 3),
                                 within_N_meanR=round(float(Rbar[[(a, b) for a in nc for b in nc if a != b]].mean()), 3)))
T0 = sum(float((A.mean(1) ** 2).sum()) for A in As); ge = 0
for _ in range(10000):
    ge += sum(float(((A * rng.choice([-1, 1], size=A.shape)).mean(1) ** 2).sum()) for A in As) >= T0
out["signflip_cross"] = dict(T=round(T0, 3), p=(ge + 1) / 10001)
# within-block agreement with the main run (different features/labels, so only rank agreement)
ps = pd.read_csv(os.path.join(M, "pair_summary.csv")); ps = ps[(ps.norm == "N1")]
e = tr.groupby(["src", "tgt", "model"]).R.mean().reset_index()
j = e.merge(ps[["src", "tgt", "model", "R"]], on=["src", "tgt", "model"], suffixes=("_e1", "_main"))
out["within_block_rank_agreement"] = {m: round(float(stats.spearmanr(g.R_e1, g.R_main)[0]), 3) for m, g in j.groupby("model")}
json.dump(out, open(os.path.join(E, "e1_results.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
print(e[(e.src.str[:2] != e.tgt.str[:2])].pivot_table(index="src", columns="tgt", values="R").round(2).to_string())
