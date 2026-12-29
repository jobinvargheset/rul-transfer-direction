"""Post hoc checks after the review of v4: shift measures that use ONLY the target's first 10 cycles/flights
(what a new fleet has), plus other review points. No retraining.
Usage: RTD_OUT=<rerun_v2>/kaggle_output/main_v3 python analysis_early.py
Writes results/early_checks.json and early_measures.csv."""
import os, sys, json, itertools
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtd
import analysis_h2h4 as H
from analysis_h2h4 import BLOCKS, FAM, U, RES

FIRST = 10


def coverage_first(s, t, first=None, k=5):
    """As analysis_h2h4.coverage (D1), with the target restricted to its first `first` cycles."""
    S = H.settings(s)
    T = np.vstack([U[t][u]["W"][:first] for u in sorted(U[t])]).astype(np.float64)
    tol = rtd.SETTING_TOL[FAM[s]]
    mu, sd = S.mean(0), np.maximum(S.std(0), tol)
    S, T = H.sub((S - mu) / sd, seed=1), H.sub((T - mu) / sd, seed=2)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(S)
    thr = max(np.quantile(nn.kneighbors(S)[0][:, 1:].mean(1), 0.95), float(np.linalg.norm(tol / sd)))
    dt = NearestNeighbors(n_neighbors=k).fit(S).kneighbors(T)[0].mean(1)
    return float(np.mean(dt <= thr))


old = pd.read_csv(os.path.join(RES, "h2h4_pairs.csv")).set_index(["src", "tgt"])
rows = []
for fam, doms in BLOCKS.items():
    for s in doms:
        norm, prep = H.make_norm("N1", fam, [U[s][k] for k in sorted(U[s])])
        Fs = H.sub(H.feats(s, norm, prep), seed=1)
        for t in doms:
            if t == s:
                continue
            Te = H.feats(t, norm, prep, first=FIRST)
            rows.append(dict(src=s, tgt=t, block=fam, D4=old.D4[(s, t)], D6=old.D6[(s, t)],
                             D1=coverage_first(s, t, FIRST), D2=H.mmd2(Fs, H.sub(Te, seed=2)),
                             D3=float(np.mean((Te < 0) | (Te > 1))), D1_full_check=coverage_first(s, t),
                             D2_full_check=H.mmd2(Fs, H.sub(H.feats(t, norm, prep), seed=2))))
        print("done", s, flush=True)
m = pd.DataFrame(rows).set_index(["src", "tgt"])
out = {"reproduces_full": dict(D1_max_diff=float((m.D1_full_check - old.D1.loc[m.index]).abs().max()),
                               D2_max_diff=float((m.D2_full_check - old.D2.loc[m.index]).abs().max()))}
m.to_csv(os.path.join(RES, "early_measures.csv"))
R12 = old.R.loc[m.index]
R4 = pd.read_csv(os.path.join(RES, "m4_pairs.csv")).set_index(["src", "tgt"]).R.loc[m.index]
lv = [x for x in ["identical", "src_sup", "src_sub", "partial", "disjoint"] if (m.D4 == x).any()]


def pairs(doms):
    return [(s, t) for s in doms for t in doms if s != t]


rho = lambda a, b: round(float(stats.spearmanr(a, b).statistic), 2)
for name, R in (("M12", R12), ("M4", R4)):
    o = out[name] = {}
    o["rho"] = {c: {"pooled": rho(m[c], R), **{b: rho(m[c][pairs(d)], R[pairs(d)]) for b, d in BLOCKS.items()}}
                for c in ["D1", "D2", "D3", "D6"]}
    df = m.reset_index().assign(R=R.values)
    # H2 form, early measures
    specs = {"full": ["D1", "D3", "D2", "D4"], "mmd": ["D2"], "null": []}
    pred = {k: H.leave_one(df, c, lv, "tgt") for k, c in specs.items()}
    o["loto_rho"] = {k: rho(p, df.R) for k, p in pred.items()}
    o["loto_within"] = {b: {k: rho(p[df.block == b], df.R[df.block == b]) for k, p in pred.items() if k != "null"} for b in BLOCKS}
    # coverage direction
    agree = n = 0
    for b, d in BLOCKS.items():
        for s, t in itertools.combinations(d, 2):
            dd = m.D1[(s, t)] - m.D1[(t, s)]
            if dd:
                n += 1; agree += int(np.sign(R[(s, t)] - R[(t, s)]) == -np.sign(dd))
    o["H3a"] = dict(agree=agree, n=n)
    # choosing a source
    for b, d in BLOCKS.items():
        for col in ["D2", "D6"]:
            pick = [min([s for s in d if s != t], key=lambda s: m[col][(s, t)]) for t in d]
            o[f"select_{col} {b}"] = dict(mean_R=round(float(np.mean([R[(s, t)] for s, t in zip(pick, d)])), 2),
                                          best=int(sum(R[(s, t)] == min(R[(u, t)] for u in d if u != t) for s, t in zip(pick, d))),
                                          random=round(float(np.mean([R[p] for p in pairs(d)])), 2))
    # risk flag
    y = (df.R > np.log(2)).astype(int).values
    prob = np.full(len(df), np.nan)
    for d in sorted(set(df.tgt)):
        te = (df.tgt == d).values; tr = ((df.src != d) & (df.tgt != d)).values
        Xtr, Xte = H.design(df[tr], ["D1", "D2", "D3", "D4"], lv)[:, :-1], H.design(df[te], ["D1", "D2", "D3", "D4"], lv)[:, :-1]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        clf = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, y[tr]); prob[te] = clf.predict_proba((Xte - mu) / sd)[:, 1]
    c = (df.block == "cmapss").values
    nb = {}
    for th in (0.1, 0.2, 0.3, 0.4, 0.5):
        flag = prob >= th; tp = np.sum(flag & (y == 1)); fp = np.sum(flag & (y == 0)); k = len(y)
        nb[str(th)] = [round(float((tp - fp * th / (1 - th)) / k), 3), round(float((y.sum() - (k - y.sum()) * th / (1 - th)) / k), 3)]
    o["risk"] = dict(n_risky=int(y.sum()), risky_cmapss=int(y[c].sum()), auroc=round(float(roc_auc_score(y, prob)), 2),
                     auroc_C=round(float(roc_auc_score(y[c], prob[c])), 2), auroc_N=round(float(roc_auc_score(y[~c], prob[~c])), 2),
                     net_benefit_model_vs_all=nb)

# other review points (full-data results)
g = old
pred = g.pred_loto_full
for b, d in BLOCKS.items():
    up = list(itertools.combinations(d, 2))
    out[f"direction_predicted_full {b}"] = [int(sum(np.sign(pred[(s, t)] - pred[(t, s)]) == np.sign(g.R[(s, t)] - g.R[(t, s)]) for s, t in up)), len(up)]
    for name, R in (("M12", R12), ("M4", R4)):
        pr = pairs(d)
        y = np.array([R[p] for p in pr])
        X = pd.get_dummies(pd.DataFrame(pr, columns=["s", "t"]), drop_first=True).astype(float).values
        X = np.c_[np.ones(len(X)), X]
        e = pd.Series(y - X @ np.linalg.lstsq(X, y, rcond=None)[0], index=pd.MultiIndex.from_tuples(pr))
        r2 = 1 - e.var(ddof=0) / y.var()
        adj = 1 - (1 - r2) * (len(y) - 1) / (len(y) - np.linalg.matrix_rank(X))
        share = sum((e[(s, t)] - e[(t, s)]) ** 2 for s, t in up) / sum((R[(s, t)] - R[(t, s)]) ** 2 for s, t in up)
        out[f"additive {name} {b}"] = dict(R2=round(float(r2), 2), adj_R2=round(float(adj), 2), pair_share_of_sq_asym=round(float(share), 2))
agree = n = 0
for d in BLOCKS.values():
    for s, t in itertools.combinations(d, 2):
        dd = g.D1[(s, t)] - g.D1[(t, s)]
        if abs(dd) > 0.02:
            n += 1; agree += int(np.sign(g.R[(s, t)] - g.R[(t, s)]) == -np.sign(dd))
out["H3a_full_dD1_gt_0.02"] = [agree, n]
out["early_D1_Cmapss"] = {f"{s}>{t}": round(float(m.D1[(s, t)]), 2) for s, t in pairs(BLOCKS["cmapss"])}

# Table 6 with the Section 3.6 definition (ratio of mean RMSE over seeds)
e1 = pd.read_csv(os.path.join(rtd.OUT, "..", "e1_v2", "results", "e1_rmse_long.csv"))
tt = e1[e1.kind == "cv"].groupby(["tgt", "model"]).rmse.mean()
tr = e1[e1.kind == "tr"].groupby(["src", "tgt", "model"]).rmse.mean()
for mod in ["M1", "M2"]:
    r = {(s, t): np.log(v / tt[(t, mod)]) for (s, t, mm), v in tr.items() if mm == mod and s[:2] != t[:2]}
    c2n = [v for (s, t), v in r.items() if s.startswith("FD")]; n2c = [v for (s, t), v in r.items() if s.startswith("DS")]
    A = [r[(s, t)] - r[(t, s)] for (s, t) in r if s.startswith("FD")]
    out[f"E1 {mod}"] = dict(C_to_N=round(float(np.mean(c2n)), 2), N_to_C=round(float(np.mean(n2c)), 2), mean_A=round(float(np.mean(A)), 2),
                            easier_from_C=int(sum(a < 0 for a in A)), n=len(A), DS04_from_C=round(float(np.mean([v for (s, t), v in r.items() if t == "DS04" and s.startswith("FD")])), 2))
json.dump(out, open(os.path.join(RES, "early_checks.json"), "w"), indent=1)
print(json.dumps(out))
