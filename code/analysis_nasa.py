"""NASA score from saved predictions (no retraining). Mean per window; d = predicted - true (capped) RUL.
Usage: python analysis_nasa.py <results folder>"""
import sys, os, json, itertools
import numpy as np, pandas as pd
from scipy import stats

R = sys.argv[1]
C = ["FD001", "FD002", "FD003", "FD004"]
N = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
FAM = {**{d: "cmapss" for d in C}, **{d: "ncmapss" for d in N}}
CAP = {"cmapss": 125, "ncmapss": 65}
Y = {d: np.minimum(np.load(os.path.join(R, "targets", d + ".npz"))["y"], CAP[FAM[d]]).astype(float) for d in FAM}


def nasa(y, p):
    d = p - y
    return float(np.mean(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


models = sorted({f.split("_")[2] for f in os.listdir(os.path.join(R, "jobs")) if f.endswith(".npz")})
rows = []
for f in os.listdir(os.path.join(R, "jobs")):
    if not f.endswith(".npz"):
        continue
    kind, src, m, n, s = f[:-4].split("_")
    if n != "N1":
        continue
    z = np.load(os.path.join(R, "jobs", f))
    for key in z.files:
        t, nn = key.split("|")
        if nn == "N1":
            rows.append((kind, src, t, m, int(s[1:]), nasa(Y[t], z[key].astype(float)),
                         float(np.sqrt(np.mean((z[key] - Y[t]) ** 2)))))
df = pd.DataFrame(rows, columns=["kind", "src", "tgt", "model", "seed", "nasa", "rmse"])
tr = df[df.kind == "tr"].groupby(["src", "tgt", "model"])[["nasa", "rmse"]].mean()
cv = df[df.kind == "cv"].groupby(["tgt", "model"])[["nasa", "rmse"]].mean()
m = tr.join(cv, on=["tgt", "model"], rsuffix="_tt")
m["R"] = np.log(m.rmse / m.rmse_tt)
m["R_nasa"] = np.log(m.nasa / m.nasa_tt)
m.round(4).to_csv(os.path.join(R, "nasa_pairs.csv"))

out = {"in_domain_nasa": {k: round(float(v), 1) for k, v in cv.nasa.items() for k in ["|".join(k)]}}
P = m[m.index.get_level_values("model").isin(["M1", "M2"])].groupby(level=["src", "tgt"])[["R", "R_nasa", "nasa"]].mean()
for b, doms in (("cmapss", C), ("ncmapss", N)):
    pr = [(s, t) for s in doms for t in doms if s != t]
    up = list(itertools.combinations(doms, 2))
    X = pd.get_dummies(pd.DataFrame(pr, columns=["s", "t"]), drop_first=True).astype(float).values
    X = np.c_[np.ones(len(X)), X]
    y = np.array([P.R_nasa[p] for p in pr])
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    out[b] = dict(
        median_nasa_transfer=round(float(np.median([P.nasa[p] for p in pr])), 1),
        median_R_nasa=round(float(np.median(y)), 2),
        rho_R_vs_R_nasa=round(float(stats.spearmanr([P.R[p] for p in pr], y).statistic), 2),
        direction_agrees=int(sum(np.sign(P.R[(s, t)] - P.R[(t, s)]) == np.sign(P.R_nasa[(s, t)] - P.R_nasa[(t, s)]) for s, t in up)),
        unordered_pairs=len(up),
        additive_R2_nasa=round(float(1 - e.var() / y.var()), 2))
json.dump(out, open(os.path.join(R, "nasa_checks.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
