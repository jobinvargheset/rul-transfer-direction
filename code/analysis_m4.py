"""M4 analysis, following STRONG_MODEL_RULES.md (fixed before the run). M4 is post hoc and exploratory.
Usage: python analysis_m4.py <rerun_v2 folder>  ->  main_v3/results/m4_checks.json, m4_pairs.csv"""
import sys, os, json, itertools, collections
import numpy as np, pandas as pd
from scipy import stats

B = sys.argv[1]
R = os.path.join(B, "kaggle_output", "main_v3", "results")
J = os.path.join(B, "kaggle_output", "m4_v1", "results", "jobs_m4")
C = ["FD001", "FD002", "FD003", "FD004"]
N = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
BLOCKS = {"cmapss": C, "ncmapss": N}
CAP = {d: 125 if d.startswith("FD") else 65 for d in C + N}
Y = {d: np.minimum(np.load(os.path.join(R, "targets", d + ".npz"))["y"], CAP[d]).astype(float) for d in C + N}
long = pd.read_csv(os.path.join(R, "rmse_long.csv"))
rng = np.random.default_rng(20261226)
NPERM = 10_000


def nasa(y, p):
    d = p - y
    return float(np.mean(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


rows, chosen = [], collections.Counter()
for d in C + N:
    for s in range(5):
        for kind in ("tr", "cv"):
            base = os.path.join(J, f"{kind}_{d}_M4_N1_s{s}")
            z = np.load(base + ".npz")
            for key in z.files:
                t = key.split("|")[0]
                p = z[key].astype(float)
                assert p.shape == Y[t].shape and np.isfinite(p).all(), (base, key)
                rows.append(dict(kind=kind, src=d, tgt=t, seed=s, rmse=float(np.sqrt(np.mean((p - Y[t]) ** 2))),
                                 nasa=nasa(Y[t], p), sd=float(p.std())))
            info = json.load(open(base + ".json"))["info"]
            for i in ([info] if kind == "tr" else info.values()):
                chosen[(d[:2], i["chosen"])] += 1
df = pd.DataFrame(rows)
assert len(df[df.kind == "cv"]) == 13 * 5 and len(df[df.kind == "tr"]) == (4 * 3 + 9 * 8) * 5
out = {"chosen": {f"{a} {b}": n for (a, b), n in sorted(chosen.items())}}

# in-domain errors and the skill gate
cv = df[df.kind == "cv"].groupby("tgt")[["rmse", "nasa"]].mean()
old = long[(long.kind == "cv") & (long.norm == "N1")].groupby(["tgt", "model"]).rmse.mean().unstack()
ind = old[["M0", "M1", "M2", "M3"]].join(cv.rmse.rename("M4"))
out["in_domain_rmse"] = {d: {m: round(float(v), 2) for m, v in ind.loc[d].items()} for d in C + N}
out["competent"] = {m: [d for d in C + N if ind.loc[d, m] < 0.9 * ind.loc[d, "M0"]] for m in ["M1", "M2", "M3", "M4"]}

# R per seed, pair means
tt = df[df.kind == "cv"].set_index(["tgt", "seed"]).rmse
ttn = df[df.kind == "cv"].set_index(["tgt", "seed"]).nasa
tr = df[df.kind == "tr"].copy()
tr["R"] = [np.log(r.rmse / tt[(r.tgt, r.seed)]) for r in tr.itertuples()]
tr["R_nasa"] = [np.log(r.nasa / ttn[(r.tgt, r.seed)]) for r in tr.itertuples()]
P = tr.groupby(["src", "tgt"])[["R", "R_nasa", "rmse", "nasa", "sd"]].mean()
P.round(4).to_csv(os.path.join(R, "m4_pairs.csv"))
ps = pd.read_csv(os.path.join(R, "pair_summary.csv"))
M12 = ps[(ps.norm == "N1") & ps.model.isin(["M1", "M2"])].groupby(["src", "tgt"])[["R", "rmse_st"]].mean()
h = pd.read_csv(os.path.join(R, "h2h4_pairs.csv")).set_index(["src", "tgt"])


def pairs(doms):
    return [(s, t) for s in doms for t in doms if s != t]


def design(doms):
    X = pd.get_dummies(pd.DataFrame(pairs(doms), columns=["s", "t"]), drop_first=True).astype(float).values
    return np.c_[np.ones(len(X)), X]


def add_r2(doms, val):
    y = np.array([val[p] for p in pairs(doms)])
    X = design(doms)
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - e.var() / y.var())


# H1 sign-flip test on A, and the pair-specific F test
S = tr.pivot_table(index=["src", "tgt"], columns="seed", values="R")
As = []
for b, doms in BLOCKS.items():
    up = list(itertools.combinations(doms, 2))
    A = np.array([(S.loc[(s, t)] - S.loc[(t, s)]).values for s, t in up])
    As.append(A)
    T0 = float((A.mean(1) ** 2).sum())
    ge = sum(float(((A * rng.choice([-1, 1], size=A.shape)).mean(1) ** 2).sum()) >= T0 for _ in range(NPERM))
    X = design(doms)
    W = S.loc[pairs(doms)]
    E = pd.DataFrame(W.values - X @ np.linalg.lstsq(X, W.values, rcond=None)[0], index=W.index)
    Q = np.array([(E.loc[(s, t)] - E.loc[(t, s)]).values / 2 for s, t in up])
    k = len(doms); df1 = (k - 1) * (k - 2) // 2; df2 = len(up) * 4
    F = 5 * (Q.mean(1) ** 2).sum() / df1 / Q.var(1, ddof=1).mean() * df1 / len(up)  # DEV-8
    df2 = 4 * df1
    M = W.mean(1)
    out[f"H1 {b}"] = dict(T=round(T0, 3), p=(ge + 1) / (NPERM + 1), median_absA=round(float(np.median(np.abs(A.mean(1)))), 3),
                          pairs_gt_2se=int(np.sum(np.abs(A.mean(1)) > 2 * A.std(1, ddof=1) / np.sqrt(5))), n=len(up))
    out[f"pair_F {b}"] = dict(F=round(float(F), 1), df1=df1, df2=df2, p=float(stats.f.sf(F, df1, df2)),
                              antisym_share_of_var=round(float(2 * (Q.mean(1) ** 2).sum() / ((M - M.mean()) ** 2).sum()), 3))
Aall = np.vstack(As)
T0 = float((Aall.mean(1) ** 2).sum())
ge = sum(float(((Aall * rng.choice([-1, 1], size=Aall.shape)).mean(1) ** 2).sum()) >= T0 for _ in range(NPERM))
out["H1 pooled"] = dict(T=round(T0, 3), p=(ge + 1) / (NPERM + 1))

# additive model, agreement with M1/M2, source selection, error measures
for b, doms in BLOCKS.items():
    pr = pairs(doms)
    up = list(itertools.combinations(doms, 2))
    sign = lambda col: int(sum(np.sign(P[col][(s, t)] - P[col][(t, s)]) == np.sign(P.R[(s, t)] - P.R[(t, s)]) for s, t in up))
    out[f"add {b}"] = dict(additive_R2=round(add_r2(doms, P.R), 2),
                           additive_R2_raw=round(add_r2(doms, {p: np.log(P.rmse[p]) for p in pr}), 2),
                           additive_R2_nasa=round(add_r2(doms, P.R_nasa), 2))
    out[f"vs_M12 {b}"] = dict(rho_R=round(float(stats.spearmanr([P.R[p] for p in pr], [M12.R[p] for p in pr]).statistic), 2),
                              direction_agrees=int(sum(np.sign(P.R[(s, t)] - P.R[(t, s)]) == np.sign(M12.R[(s, t)] - M12.R[(t, s)]) for s, t in up)),
                              n=len(up), median_R_M4=round(float(np.median([P.R[p] for p in pr])), 2),
                              median_R_M12=round(float(np.median([M12.R[p] for p in pr])), 2),
                              median_rmse_M4=round(float(np.median([P.rmse[p] for p in pr])), 2),
                              median_rmse_M12=round(float(np.median([M12.rmse_st[p] for p in pr])), 2))
    out[f"measures {b}"] = dict(sign_R_vs_raw=sign("rmse"), sign_R_vs_nasa=sign("R_nasa"), n=len(up),
                                rho_R_vs_Rnasa=round(float(stats.spearmanr([P.R[p] for p in pr], [P.R_nasa[p] for p in pr]).statistic), 2))
    res = {k: [] for k in ["MMD", "earlyMMD", "record", "random", "best"]}
    hit = {k: 0 for k in ["MMD", "earlyMMD", "record"]}
    for t in doms:
        cand = [s for s in doms if s != t]
        r = {s: P.R[(s, t)] for s in cand}
        pick = dict(MMD=min(cand, key=lambda s: h.D2[(s, t)]), earlyMMD=min(cand, key=lambda s: h.D6[(s, t)]),
                    record=min(cand, key=lambda s: np.mean([P.R[(s, u)] for u in doms if u not in (s, t)])))
        for k, s in pick.items():
            res[k].append(r[s]); hit[k] += int(s == min(r, key=r.get))
        res["random"].append(np.mean(list(r.values()))); res["best"].append(min(r.values()))
    out[f"selection {b}"] = dict(mean_R={k: round(float(np.mean(v)), 2) for k, v in res.items()}, picked_best=hit, targets=len(doms))
    out[f"rho_shift {b}"] = {c: round(float(stats.spearmanr([h[c][p] for p in pr], [P.R[p] for p in pr]).statistic), 2) for c in ["D2", "D6"]}
out["rho_shift pooled"] = {c: round(float(stats.spearmanr(h[c], P.R.loc[h.index]).statistic), 2) for c in ["D2", "D6"]}
out["near_constant_transfer_pairs"] = int((P.sd < 1).sum())

# coverage direction (H3a) and agreement of source and target effects with M1/M2 (reported, not re-tested in the primary family)
k = n = 0
for b, doms in BLOCKS.items():
    for s, t in itertools.combinations(doms, 2):
        d = h.D1[(s, t)] - h.D1[(t, s)]
        if d:
            n += 1
            k += int(np.sign(P.R[(s, t)] - P.R[(t, s)]) == -np.sign(d))
    pr = pairs(doms)
    for lvl, side in ((0, "source"), (1, "target")):
        a = M12.R.loc[pr].groupby(level=lvl).mean()
        m4 = P.R.loc[pr].groupby(level=lvl).mean().loc[a.index]
        out[f"{side}_effect {b}"] = dict(rho_with_M12=round(float(stats.spearmanr(a, m4).statistic), 2),
                                         M4={i: round(float(v), 2) for i, v in m4.items()})
out["H3a"] = dict(agree=k, n=n, p=round(float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue), 3))

json.dump(out, open(os.path.join(R, "m4_checks.json"), "w"), indent=1)
print(json.dumps(out))
