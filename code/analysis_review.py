"""Checks added after the review of Manuscript_RESS_v2 (26 December 2026). Saved results only, no retraining.
All are exploratory and post hoc. Usage: python analysis_review.py <rerun_v2 folder>"""
import sys, os, json, itertools
import numpy as np, pandas as pd
from scipy import stats

B = sys.argv[1]
R = os.path.join(B, "kaggle_output", "main_v3", "results")
J, T = os.path.join(R, "jobs"), os.path.join(R, "targets")
C = ["FD001", "FD002", "FD003", "FD004"]
N = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
BLOCKS = {"cmapss": C, "ncmapss": N}
ps = pd.read_csv(os.path.join(R, "pair_summary.csv"))
h = pd.read_csv(os.path.join(R, "h2h4_pairs.csv"))
long = pd.read_csv(os.path.join(R, "rmse_long.csv"))
out = {}


def pairs(doms):
    return [(s, t) for s in doms for t in doms if s != t]


def add_r2(doms, val):
    pr = pairs(doms)
    y = np.array([val[p] for p in pr])
    X = pd.get_dummies(pd.DataFrame(pr, columns=["s", "t"]), drop_first=True).astype(float).values
    X = np.c_[np.ones(len(X)), X]
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - e.var() / y.var())


# 1. calibrated test of the pair-specific (antisymmetric) part: F test on seed-level values
tt = long[(long.kind == "cv") & (long.norm == "N1")].set_index(["tgt", "model", "seed"]).rmse
tr = long[(long.kind == "tr") & (long.norm == "N1") & long.model.isin(["M1", "M2", "M3"])].copy()
tr["R"] = [np.log(r.rmse / tt[(r.tgt, r.model, r.seed)]) for r in tr.itertuples()]
out["pair_F"] = {}
for m, g0 in tr.groupby("model"):
    for b, doms in BLOCKS.items():
        W = g0[g0.src.isin(doms) & g0.tgt.isin(doms)].pivot_table(index=["src", "tgt"], columns="seed", values="R").loc[pairs(doms)]
        X = pd.get_dummies(pd.DataFrame(pairs(doms), columns=["s", "t"]), drop_first=True).astype(float).values
        X = np.c_[np.ones(len(X)), X]
        E = pd.DataFrame(W.values - X @ np.linalg.lstsq(X, W.values, rcond=None)[0], index=W.index)
        A = np.array([(E.loc[(s, t)] - E.loc[(t, s)]).values / 2 for s, t in itertools.combinations(doms, 2)])
        k = len(doms); df1 = (k - 1) * (k - 2) // 2; df2 = len(A) * 4
        F = 5 * (A.mean(1) ** 2).sum() / df1 / A.var(1, ddof=1).mean() * df1 / len(A)  # DEV-8: residual noise is shrunk by df1/n_pairs
        df2 = 4 * df1
        M = W.mean(1)
        share = float(2 * (A.mean(1) ** 2).sum() / ((M - M.mean()) ** 2).sum())
        out["pair_F"][f"{m} {b}"] = dict(F=round(float(F), 1), df1=df1, df2=df2, p=float(stats.f.sf(F, df1, df2)),
                                         antisym_share_of_var=round(share, 3))

# 2. H4 by model
out["H4_model"] = {}
for m in ["M1", "M2", "M3"]:
    for b, doms in list(BLOCKS.items()) + [("all", None)]:
        v = {}
        for n in ["N1", "N2"]:
            x = ps[(ps.norm == n) & (ps.model == m)].set_index(["src", "tgt"]).R
            bl = [doms] if doms else [C, N]
            v[n] = np.array([abs(x[(s, t)] - x[(t, s)]) for d in bl for s, t in itertools.combinations(d, 2)])
        out["H4_model"][f"{m} {b}"] = dict(N1=round(float(np.median(v["N1"])), 2), N2=round(float(np.median(v["N2"])), 2),
                                           p=round(float(stats.wilcoxon(v["N1"], v["N2"]).pvalue), 3))

# 3. leave-one-target-out, same pooled fit as H2 (block term), correlation reported within each dataset
out["loto_within"] = {}
for name, col in (("MMD", "D2"), ("earlyMMD", "D6")):
    pred = pd.Series(index=h.index, dtype=float)
    for t in sorted(set(h.tgt)):
        trn, te = h[(h.tgt != t) & (h.src != t)], h[h.tgt == t]
        mu, sd = trn[col].mean(), trn[col].std()
        X = lambda d: np.c_[np.ones(len(d)), (d.block == "ncmapss").astype(float), (d[col] - mu) / sd]
        pred[te.index] = X(te) @ np.linalg.lstsq(X(trn), trn.R.values, rcond=None)[0]
    for b in BLOCKS:
        g = h[h.block == b]
        out["loto_within"][f"{name} {b}"] = round(float(stats.spearmanr(pred[g.index], g.R).statistic), 2)
        out["loto_within"][f"full {b}"] = round(float(stats.spearmanr(g.pred_loto_full, g.R).statistic), 2)
        out["loto_within"][f"insample {col} {b}"] = round(float(stats.spearmanr(g[col], g.R).statistic), 2)

# 4. raw-error view and LightGBM only
P = ps[(ps.norm == "N1") & ps.model.isin(["M1", "M2"])].groupby(["src", "tgt"])[["R", "rmse_st", "rmse_tt"]].mean()
M1 = ps[(ps.norm == "N1") & (ps.model == "M1")].set_index(["src", "tgt"]).R
D1 = {(r.src, r.tgt): r.D1 for r in h.itertuples()}
for b, doms in BLOCKS.items():
    up = list(itertools.combinations(doms, 2))
    agree = sum(np.sign(P.R[(s, t)] - P.R[(t, s)]) == np.sign(P.rmse_st[(s, t)] - P.rmse_st[(t, s)]) for s, t in up)
    cov = [(s, t) for s, t in up if D1[(s, t)] != D1[(t, s)]]
    h3raw = sum(np.sign(P.rmse_st[(s, t)] - P.rmse_st[(t, s)]) == -np.sign(D1[(s, t)] - D1[(t, s)]) for s, t in cov)
    out[f"raw {b}"] = dict(sign_agree=int(agree), n=len(up), additive_R2_raw=round(add_r2(doms, {p: np.log(P.rmse_st[p]) for p in pairs(doms)}), 2),
                           additive_R2=round(add_r2(doms, P.R), 2), additive_R2_LightGBM=round(add_r2(doms, M1), 2),
                           H3a_raw=[int(h3raw), len(cov)])
g = h.set_index(["src", "tgt"])
out["rho_LightGBM"] = {c: round(float(stats.spearmanr(g[c], M1.loc[g.index]).statistic), 2) for c in ["D2", "D6"]}

# 5. lifetime
prep = os.path.join(B, "kaggle_output", "main_v3", "prep")
tg = {d: np.load(os.path.join(T, f"{d}.npz")) for d in C + N}
life = {d: float(pd.Series(z["cycle"]).groupby(z["uid"]).max().mean()) for d, z in tg.items()}
out["mean_life"] = {d: round(v, 1) for d, v in life.items()}
sm = h.groupby("src").R.mean()
tm = h.groupby("tgt").R.mean()
tte = P.rmse_tt.groupby("tgt").mean()
for b, doms in BLOCKS.items():
    pr = pairs(doms)
    y = np.array([P.R[p] for p in pr])
    x = np.array([np.log(life[s] / life[t]) for s, t in pr])
    X = np.c_[np.ones(len(x)), x, np.abs(x)]
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    out[f"life {b}"] = dict(R2_of_R_from_life=round(float(1 - e.var() / y.var()), 2),
                            rho_sourcemeanR_life=round(float(stats.spearmanr(sm[doms], [life[d] for d in doms]).statistic), 2),
                            rho_targetmeanR_indomainRMSE=round(float(stats.spearmanr(tm[doms], tte[doms]).statistic), 2))

# 6. choosing a source for a target
out["selection"] = {}
for b, doms in BLOCKS.items():
    res = {k: [] for k in ["MMD", "earlyMMD", "record", "random", "best"]}
    hit = {k: 0 for k in ["MMD", "earlyMMD", "record"]}
    for t in doms:
        cand = [s for s in doms if s != t]
        r = {s: P.R[(s, t)] for s in cand}
        pick = dict(MMD=min(cand, key=lambda s: g.D2[(s, t)]), earlyMMD=min(cand, key=lambda s: g.D6[(s, t)]),
                    record=min(cand, key=lambda s: np.mean([P.R[(s, u)] for u in doms if u not in (s, t)])))
        for k, s in pick.items():
            res[k].append(r[s]); hit[k] += s == min(r, key=r.get)
        res["random"].append(np.mean(list(r.values()))); res["best"].append(min(r.values()))
    out["selection"][b] = dict(mean_R={k: round(float(np.mean(v)), 2) for k, v in res.items()}, picked_best=hit, targets=len(doms))

# 7. engine bootstrap (target engines only; training is not repeated)
rng = np.random.default_rng(7)
NB = 2000
W = {}
for d, z in tg.items():
    uid, code = np.unique(z["uid"], return_inverse=True)
    n = len(uid)
    w = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(NB)], float)
    w[0] = 1.0  # first replicate = observed data
    W[d] = (np.minimum(z["y"].astype(float), 125 if d.startswith("FD") else 65), code, np.bincount(code).astype(float), w)


def boot_rmse(path, key, d):
    y, code, cnt, w = W[d]
    sse = np.bincount(code, weights=(np.load(path)[key].astype(float) - y) ** 2)
    return np.sqrt(w @ sse / (w @ cnt))


Rb = {}
for m in ["M1", "M2"]:
    tt_b = {d: np.mean([boot_rmse(os.path.join(J, f"cv_{d}_{m}_N1_s{k}.npz"), f"{d}|N1", d) for k in range(5)], axis=0) for d in C + N}
    for b, doms in BLOCKS.items():
        for s in doms:
            Z = [os.path.join(J, f"tr_{s}_{m}_N1_s{k}.npz") for k in range(5)]
            for t in doms:
                if t != s:
                    st = np.mean([boot_rmse(z, f"{t}|N1", t) for z in Z], axis=0)
                    Rb.setdefault((s, t), []).append(np.log(st / tt_b[t]))
Rb = {p: np.mean(v, axis=0) for p, v in Rb.items()}
ci = lambda v: [round(float(np.quantile(v, .025)), 2), round(float(np.quantile(v, .975)), 2)]
out["boot_check_max_diff"] = round(float(max(abs(Rb[p][0] - P.R[p]) for p in Rb)), 3)
for b, doms in BLOCKS.items():
    up = list(itertools.combinations(doms, 2))
    clear = sum(not (np.quantile(Rb[(s, t)] - Rb[(t, s)], .025) <= 0 <= np.quantile(Rb[(s, t)] - Rb[(t, s)], .975)) for s, t in up)
    r2 = np.array([add_r2(doms, {p: Rb[p][i] for p in pairs(doms)}) for i in range(NB)])
    out[f"boot {b}"] = dict(pairs_A_clear_of_zero=int(clear), n=len(up), additive_R2_ci=ci(r2))
keys = list(zip(h.src, h.tgt))
M = np.array([Rb[p] for p in keys])
out["boot_rho_D6_ci"] = ci(np.array([stats.spearmanr(h.D6, M[:, i]).statistic for i in range(NB)]))

# 8. cross-dataset arm: resample domains instead of treating 36 pairs as independent
e = pd.read_csv(os.path.join(B, "kaggle_output", "e1_v2", "results", "e1_pair_summary.csv"))
out["E1_domain_boot"] = {}
for m, g1 in e.groupby("model"):
    r = g1.set_index(["src", "tgt"]).R
    A = np.array([[r[(c, n)] - r[(n, c)] for n in N] for c in C])
    v = [A[np.ix_(rng.integers(0, 4, 4), rng.integers(0, 9, 9))].mean() for _ in range(5000)]
    out["E1_domain_boot"][m] = dict(mean_A=round(float(A.mean()), 2), ci=ci(np.array(v)))

# 9. H3b against other reference groups
lv = ["identical", "src_sup", "src_sub", "disjoint"]
Z = np.c_[[(h.D1 - h.D1.mean()) / h.D1.std()][0], (h.D3 - h.D3.mean()) / h.D3.std()]
X = np.c_[np.ones(len(h)), (h.block == "ncmapss").astype(float), h.D1, h.D3, np.column_stack([(h.D4 == k).astype(float) for k in lv[1:]])]
beta = np.linalg.lstsq(X, h.R.values, rcond=None)[0]
dof = len(h) - np.linalg.matrix_rank(X)
cov = np.linalg.pinv(X.T @ X) * ((h.R.values - X @ beta) ** 2).sum() / dof
out["H3b_contrasts"] = {}
for ref, c in (("vs identical", [0, 0, 0, 0, 1, 0, 0]), ("vs disjoint", [0, 0, 0, 0, 1, 0, -1]), ("vs source-subset", [0, 0, 0, 0, 1, -1, 0])):
    c = np.array(c, float); est = float(c @ beta); se = float(np.sqrt(c @ cov @ c)); q = stats.t.ppf(.95, dof)
    out["H3b_contrasts"][ref] = dict(coef=round(est, 3), ci90=[round(est - q * se, 3), round(est + q * se, 3)])

json.dump(out, open(os.path.join(R, "review_checks.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
