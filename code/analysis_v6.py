"""Checks added after the review of Manuscript_RESS_v5 (29 December 2026, DEV-9). Saved results only, no retraining.
All are post hoc and exploratory. Usage: python analysis_v6.py <rerun_v2 folder>
1. Source/target decomposition under references that do not use the target's own small CV error.
2. Age-only rule: does it reproduce the models' source/target pattern and harder directions?
3. Risk flag and H2 model without the fault relation D4 (not known before failures), whole-life and early-life measures.
4. Pair-specific part: parametric bootstrap that resamples whole seeds (keeps the dependence between pairs that
   share a target's in-domain reference), instead of the scaled F test of DEV-8.
5. H1 statistic against engine-resampling noise is not recomputed here (needs per-window predictions); see review_checks.json."""
import sys, os, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

B = sys.argv[1]
R = os.path.join(B, "kaggle_output", "main_v3", "results")
C = ["FD001", "FD002", "FD003", "FD004"]
N = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
BLOCKS = {"cmapss": C, "ncmapss": N}
long = pd.read_csv(os.path.join(R, "rmse_long.csv"))
h = pd.read_csv(os.path.join(R, "h2h4_pairs.csv"))
early = pd.read_csv(os.path.join(R, "early_measures.csv"))
age = pd.read_csv(os.path.join(R, "age_reference_pairs.csv"))
out = {}
rng = np.random.default_rng(29122026)


def pairs(doms): return [(s, t) for s in doms for t in doms if s != t]


def X_add(doms):
    X = pd.get_dummies(pd.DataFrame(pairs(doms), columns=["s", "t"]), drop_first=True).astype(float).values
    return np.c_[np.ones(len(X)), X]


def shares(doms, val):
    """variance explained by source only, target only, source + target (OLS on dummies)"""
    pr = pairs(doms); y = np.array([val[p] for p in pr]); res = {}
    for name, cols in (("source", ["s"]), ("target", ["t"]), ("both", ["s", "t"])):
        X = pd.get_dummies(pd.DataFrame(pr, columns=["s", "t"])[cols], drop_first=True).astype(float).values
        X = np.c_[np.ones(len(X)), X]
        e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        res[name] = round(float(1 - e.var() / y.var()), 3)
    return res


def effects(doms, val, side):
    pr = pairs(doms)
    return pd.Series({d: np.mean([val[p] for p in pr if p[0 if side == "s" else 1] == d]) for d in doms})


# ---------------------------------------------------------------- 1. references
tr = long[(long.kind == "tr") & (long.norm == "N1") & long.model.isin(["M1", "M2"])]
cv = long[(long.kind == "cv") & (long.norm == "N1")]
rm_tr = tr.groupby(["src", "tgt", "model"]).rmse.mean()                     # seed mean transfer RMSE
rm_cv = cv.groupby(["tgt", "model"]).rmse.mean()                            # seed mean in-domain RMSE
ref = {
    "own (R, as in the paper)": lambda s, t, m: rm_cv[(t, m)],
    "constant predictor M0 in-domain": lambda s, t, m: rm_cv[(t, "M0")],
    "pooled M1+M2 in-domain": lambda s, t, m: np.mean([rm_cv[(t, "M1")], rm_cv[(t, "M2")]]),
    "none (raw RMSE)": lambda s, t, m: 1.0,
}
out["references"] = {}
for name, f in ref.items():
    val = {}
    for (s, t, m), v in rm_tr.items(): val.setdefault((s, t), []).append(np.log(v / f(s, t, m)))
    val = {k: float(np.mean(v)) for k, v in val.items()}
    blk = {}
    for b, doms in BLOCKS.items():
        sh = shares(doms, val)
        tgt_eff = effects(doms, val, "t"); src_eff = effects(doms, val, "s")
        indom = pd.Series({d: np.mean([rm_cv[(d, "M1")], rm_cv[(d, "M2")]]) for d in doms})
        blk[b] = dict(variance_explained=sh,
                      rho_target_effect_vs_indomain_error=round(float(stats.spearmanr(tgt_eff, indom[tgt_eff.index])[0]), 2),
                      best_sources=list(src_eff.sort_values().index[:3]), worst_sources=list(src_eff.sort_values().index[-2:]),
                      hardest_targets=list(tgt_eff.sort_values().index[-2:]))
        if b == "ncmapss":
            blk[b]["harder_direction_same_as_R"] = None
    out["references"][name] = blk
    out["references"][name]["_val"] = val
# agreement of harder direction with R under each reference
base = out["references"]["own (R, as in the paper)"]["_val"]
for name in ref:
    v = out["references"][name].pop("_val")
    for b, doms in BLOCKS.items():
        up = [(s, t) for i, s in enumerate(doms) for t in doms[i + 1:]]
        same = sum(np.sign(v[(s, t)] - v[(t, s)]) == np.sign(base[(s, t)] - base[(t, s)]) for s, t in up)
        out["references"][name][b]["harder_direction_same_as_R"] = f"{same} of {len(up)}"
        rho = stats.spearmanr([v[(s, t)] - v[(t, s)] for s, t in up], [base[(s, t)] - base[(t, s)] for s, t in up])[0]
        out["references"][name][b]["rho_A_with_R"] = round(float(rho), 2)

# ---------------------------------------------------------------- 2. age-only rule
ag = age.set_index(["src", "tgt"])
lv_age = {k: float(np.log(v)) for k, v in ag.rmse_age.items()}
lv_mod = {k: float(np.log((r.M1 + r.M2) / 2)) for k, r in ag.iterrows()}
out["age_only"] = {}
for b, doms in BLOCKS.items():
    up = [(s, t) for i, s in enumerate(doms) for t in doms[i + 1:]]
    same = sum(np.sign(lv_age[(s, t)] - lv_age[(t, s)]) == np.sign(lv_mod[(s, t)] - lv_mod[(t, s)]) for s, t in up)
    rho_pairs = stats.spearmanr([lv_age[p] for p in pairs(doms)], [lv_mod[p] for p in pairs(doms)])[0]
    rho_A = stats.spearmanr([lv_age[(s, t)] - lv_age[(t, s)] for s, t in up], [lv_mod[(s, t)] - lv_mod[(t, s)] for s, t in up])[0]
    out["age_only"][b] = dict(variance_explained_ln_rmse_age=shares(doms, lv_age),
                              variance_explained_ln_rmse_models=shares(doms, lv_mod),
                              harder_direction_same_as_models=f"{same} of {len(up)}",
                              rho_pairs_ln_rmse=round(float(rho_pairs), 2), rho_A=round(float(rho_A), 2),
                              note="age-only rule is deterministic: no seeds, so H1 cannot be applied to it")

# ---------------------------------------------------------------- 3. flag and H2 without D4
def design(df, cols, lv):
    X = [df[c].values.astype(float) for c in cols if c != "D4"]
    if "D4" in cols:
        for l in lv[1:]: X.append((df.D4 == l).astype(float).values)
    return np.column_stack(X)


def loto_flag(df, cols, lv):
    y = (df.R > np.log(2)).astype(int).values; prob = np.full(len(df), np.nan)
    for d in sorted(set(df.tgt)):
        te = (df.tgt == d).values; trn = ((df.src != d) & (df.tgt != d)).values
        Xtr, Xte = design(df[trn], cols, lv), design(df[te], cols, lv)
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        if len(set(y[trn])) < 2: prob[te] = y[trn].mean(); continue
        clf = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, y[trn]); prob[te] = clf.predict_proba((Xte - mu) / sd)[:, 1]
    res = dict(all=round(float(roc_auc_score(y, prob)), 2))
    for b in BLOCKS:
        m = (df.block == b).values
        res[b] = round(float(roc_auc_score(y[m], prob[m])), 2) if len(set(y[m])) == 2 else None
    return res


def loto_h2(df, cols, lv):
    pred = pd.Series(np.nan, index=df.index)
    for d in sorted(set(df.src) | set(df.tgt)):
        te = df[df.tgt == d]; trn = df[(df.src != d) & (df.tgt != d)]
        Xtr = np.c_[design(trn, cols, lv), (trn.block == "ncmapss").astype(float)] if cols else (trn.block == "ncmapss").astype(float).values[:, None]
        Xte = np.c_[design(te, cols, lv), (te.block == "ncmapss").astype(float)] if cols else (te.block == "ncmapss").astype(float).values[:, None]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        Xtr, Xte = np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd], np.c_[np.ones(len(Xte)), (Xte - mu) / sd]
        pred[te.index] = Xte @ np.linalg.lstsq(Xtr, trn.R.values, rcond=None)[0]
    res = dict(all=round(float(stats.spearmanr(pred, df.R)[0]), 2))
    for b in BLOCKS:
        m = df.block == b; res[b] = round(float(stats.spearmanr(pred[m], df.R[m])[0]), 2)
    return res


lv = ["identical", "src_sup", "src_sub", "disjoint"]
lv = [x for x in lv if (h.D4 == x).any()]
eh = early.merge(h[["src", "tgt", "R"]], on=["src", "tgt"])
out["flag_auroc_loto"] = {
    "whole life, D1-D4 (paper)": loto_flag(h, ["D1", "D2", "D3", "D4"], lv),
    "whole life, D1-D3 (no D4)": loto_flag(h, ["D1", "D2", "D3"], lv),
    "early life, D1-D4": loto_flag(eh, ["D1", "D2", "D3", "D4"], lv),
    "early life, D1-D3 (no D4)": loto_flag(eh, ["D1", "D2", "D3"], lv),
    "early life, D6 only": loto_flag(eh, ["D6"], lv),
}
out["h2_loto_rho"] = {
    "whole life, D1+D2+D3+D4 (paper)": loto_h2(h, ["D1", "D3", "D2", "D4"], lv),
    "whole life, D1+D2+D3 (no D4)": loto_h2(h, ["D1", "D3", "D2"], lv),
    "whole life, D2 only": loto_h2(h, ["D2"], lv),
    "early life, D1+D2+D3 (no D4)": loto_h2(eh, ["D1", "D3", "D2"], lv),
    "early life, D6 only": loto_h2(eh, ["D6"], lv),
}

# ---------------------------------------------------------------- 4. seed-resampling bootstrap for the pair-specific part
tt = cv.set_index(["tgt", "model", "seed"]).rmse
tr3 = tr.copy(); tr3["R"] = [np.log(r.rmse / tt[(r.tgt, r.model, r.seed)]) for r in tr3.itertuples()]
out["pair_specific_bootstrap"] = {}
NB = 5000
for m, g0 in tr3.groupby("model"):
    for b, doms in BLOCKS.items():
        pr = pairs(doms); idx = {p: i for i, p in enumerate(pr)}
        W = g0[g0.src.isin(doms) & g0.tgt.isin(doms)].pivot_table(index=["src", "tgt"], columns="seed", values="R").loc[pr].values  # pairs x seeds
        X = X_add(doms); H = X @ np.linalg.pinv(X)
        anti = np.array([idx[(t, s)] for s, t in pr])

        def stat(Wm):
            mbar = Wm.mean(1); e = mbar - H @ mbar
            a = (e - e[anti]) / 2
            return float(np.sum(a ** 2) / 2)                          # each unordered pair counted once
        obs = stat(W)
        fit = H @ W.mean(1)                                           # additive (null) fit of the seed means
        dev = W - W.mean(1, keepdims=True)                            # seed deviations, whole columns kept together
        ns = W.shape[1]; null = np.empty(NB)
        for i in range(NB):
            cols = rng.integers(0, ns, ns)
            Wb = fit[:, None] + dev[:, cols] * np.sqrt(ns / (ns - 1))
            null[i] = stat(Wb)
        p = (1 + np.sum(null >= obs)) / (NB + 1)
        out["pair_specific_bootstrap"][f"{m}_{b}"] = dict(stat=round(obs, 3), null_median=round(float(np.median(null)), 3), p=round(float(p), 4))

# calibration of the bootstrap: data generated under the null with the observed noise, 200 trials, N-CMAPSS M1
cal = {}
for m in ("M1", "M2"):
    g0 = tr3[tr3.model == m]; doms = N; pr = pairs(doms); idx = {p: i for i, p in enumerate(pr)}
    W = g0[g0.src.isin(doms) & g0.tgt.isin(doms)].pivot_table(index=["src", "tgt"], columns="seed", values="R").loc[pr].values
    X = X_add(doms); H = X @ np.linalg.pinv(X); anti = np.array([idx[(t, s)] for s, t in pr])
    fit = H @ W.mean(1); dev = W - W.mean(1, keepdims=True); ns = W.shape[1]
    rej = 0; NT, NBc = 200, 500
    for k in range(NT):
        Wn = fit[:, None] + dev[:, rng.permutation(ns)] * rng.choice([-1, 1], size=(1, ns))   # null data, noise kept jointly
        def stat(Wm):
            mbar = Wm.mean(1); e = mbar - H @ mbar; a = (e - e[anti]) / 2; return float(np.sum(a ** 2) / 2)
        o = stat(Wn); f2 = H @ Wn.mean(1); d2 = Wn - Wn.mean(1, keepdims=True)
        nl = [stat(f2[:, None] + d2[:, rng.integers(0, ns, ns)] * np.sqrt(ns / (ns - 1))) for _ in range(NBc)]
        rej += (1 + np.sum(np.array(nl) >= o)) / (NBc + 1) < 0.05
    cal[m] = round(rej / NT, 3)
out["pair_specific_bootstrap"]["size_under_null_ncmapss_200_trials"] = cal

json.dump(out, open(os.path.join(R, "v6_checks.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
