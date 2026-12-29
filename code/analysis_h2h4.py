"""Shift measures D1-D8 and tests H2, H3a, H3b, H4, Holm, risk flag. Choices fixed in DEVIATIONS.md CLAR-2.
Usage (from the study folder): RTD_OUT=kaggle_output/main_v2 python code/analysis_h2h4.py"""
import os, sys, json, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtd
from rtd import load_units, make_norm

RES = os.path.join(rtd.OUT, "results")
BLOCKS = {"cmapss": ["FD001", "FD002", "FD003", "FD004"],
          "ncmapss": ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]}
FAM = {d: f for f, ds in BLOCKS.items() for d in ds}
FAULTS = {"FD001": {"HPC"}, "FD002": {"HPC"}, "FD003": {"HPC", "fan"}, "FD004": {"HPC", "fan"},
          "DS01": {"HPT"}, "DS02": {"HPT", "LPT"}, "DS03": {"HPT", "LPT"}, "DS04": {"fan"}, "DS05": {"HPC"},
          "DS06": {"LPC", "HPC"}, "DS07": {"LPT"}, "DS08a": {"fan", "LPC", "HPC", "HPT", "LPT"},
          "DS08c": {"fan", "LPC", "HPC", "HPT", "LPT"}}
NCOND = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
NSUB = 2000
U = {d: load_units(d) for f in BLOCKS.values() for d in f}


def sub(A, n=NSUB, seed=0):
    if len(A) <= n: return A
    return A[np.random.default_rng(seed).choice(len(A), n, replace=False)]


def mmd2(X, Y):
    Z = np.vstack([X, Y]).astype(np.float64); q = (Z ** 2).sum(1)
    d = np.maximum(q[:, None] + q[None, :] - 2 * Z @ Z.T, 0)
    h = np.median(d[np.triu_indices(len(Z), 1)]); K = np.exp(-d / max(h, 1e-12)); n = len(X)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())


def swd(X, Y, nproj=200, seed=0):
    rng = np.random.default_rng(seed); P = rng.normal(size=(X.shape[1], nproj)); P /= np.linalg.norm(P, axis=0)
    qs = np.linspace(0, 1, 200)
    return float(np.mean([np.mean(np.abs(np.quantile(X @ P[:, i], qs) - np.quantile(Y @ P[:, i], qs))) for i in range(nproj)]))


def feats(d, norm, prep, first=None):
    us = [prep(U[d][k]) for k in sorted(U[d])]
    if first: us = [{**u, "X": u["X"][:first], "W": u["W"][:first]} for u in us]
    return np.vstack([norm.transform(u) for u in us])


def settings(d): return np.vstack([U[d][k]["W"] for k in sorted(U[d])]).astype(np.float64)


def coverage(s, t, k=5):
    from sklearn.neighbors import NearestNeighbors
    S, T = settings(s), settings(t)
    tol = rtd.SETTING_TOL[FAM[s]]                       # DEV-4: differences below the tolerance are the same condition
    mu, sd = S.mean(0), np.maximum(S.std(0), tol)
    S, T = sub((S - mu) / sd, seed=1), sub((T - mu) / sd, seed=2)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(S)
    thr = max(np.quantile(nn.kneighbors(S)[0][:, 1:].mean(1), 0.95), float(np.linalg.norm(tol / sd)))
    dt = NearestNeighbors(n_neighbors=k).fit(S).kneighbors(T)[0].mean(1)
    return float(np.mean(dt <= thr))


def fault_code(s, t):
    a, b = FAULTS[s], FAULTS[t]
    return "identical" if a == b else "src_sup" if a > b else "src_sub" if a < b else "partial" if a & b else "disjoint"


def nclass(d):
    return 0 if FAM[d] == "cmapss" else len({int(c) for k in U[d] for c in np.unique(U[d][k]["fc"])})


def domain_acc(X, Y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    Z = np.vstack([X, Y]); lab = np.r_[np.zeros(len(X)), np.ones(len(Y))]
    return float(cross_val_score(LogisticRegression(max_iter=2000), Z, lab, cv=5).mean())


def d7(s, t):
    ps = []
    for k in range(5):
        f = os.path.join(RES, "jobs", f"tr_{s}_M1_N1_s{k}.npz")
        ps.append(np.load(f)[f"{t}|N1"])
    return float(np.mean(np.std(np.vstack(ps), axis=0)))


def measures():
    rows = []
    for fam, doms in BLOCKS.items():
        for s in doms:
            norm, prep = make_norm("N1", fam, [U[s][k] for k in sorted(U[s])])
            Fs = sub(feats(s, norm, prep), seed=1); Es = sub(feats(s, norm, prep, first=10), seed=1)
            for t in doms:
                if t == s: continue
                Ft_full = feats(t, norm, prep); Ft = sub(Ft_full, seed=2); Et = sub(feats(t, norm, prep, first=10), seed=2)
                rows.append(dict(src=s, tgt=t, block=fam, D1=coverage(s, t), D2=mmd2(Fs, Ft), D2_swd=swd(Fs, Ft),
                                 D3=float(np.mean((Ft_full < 0) | (Ft_full > 1))), D4=fault_code(s, t),
                                 D5_cond=NCOND.get(s, 1) - NCOND.get(t, 1), D5_fault=len(FAULTS[s]) - len(FAULTS[t]),
                                 D5_class=nclass(s) - nclass(t), D6=mmd2(Es, Et), D7=d7(s, t), D8=domain_acc(Fs, Ft)))
                print(s, t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k.startswith("D")}, flush=True)
    m = pd.DataFrame(rows); m.to_csv(os.path.join(RES, "shift_measures.csv"), index=False); return m


def outcome(norm="N1"):
    ps = pd.read_csv(os.path.join(RES, "pair_summary.csv"))
    p = ps[(ps.norm == norm) & ps.model.isin(["M1", "M2"])].groupby(["src", "tgt"]).R.mean().rename("R").reset_index()
    return p


def design(df, cols, d4_levels):
    X = [df[c].values.astype(float) for c in cols if c != "D4"]
    if "D4" in cols:
        for lv in d4_levels[1:]: X.append((df.D4 == lv).astype(float).values)
    X.append((df.block == "ncmapss").astype(float).values)
    return np.column_stack(X) if X else np.zeros((len(df), 0))


def ols_fit_predict(tr, te, cols, lv):
    Xtr, Xte = design(tr, cols, lv), design(te, cols, lv)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Xtr, Xte = np.c_[np.ones(len(Xtr)), Xtr], np.c_[np.ones(len(Xte)), Xte]
    b = np.linalg.lstsq(Xtr, tr.R.values, rcond=None)[0]; return Xte @ b


def leave_one(df, cols, lv, role):
    pred = pd.Series(np.nan, index=df.index)
    for d in sorted(set(df.src) | set(df.tgt)):
        te = df[df[role] == d]; tr = df[(df.src != d) & (df.tgt != d)]
        pred[te.index] = ols_fit_predict(tr, te, cols, lv)
    return pred


def main():
    from scipy import stats
    f = os.path.join(RES, "shift_measures.csv")
    M = pd.read_csv(f) if os.path.exists(f) else measures()
    df = M.merge(outcome("N1"), on=["src", "tgt"]); lv = ["identical", "src_sup", "src_sub", "partial", "disjoint"]
    lv = [x for x in lv if (df.D4 == x).any()]
    out = {}
    # ---------------- H2
    specs = {"full": ["D1", "D3", "D2", "D4"], "mmd": ["D2"], "null": []}
    for role, name in (("tgt", "LOTO"), ("src", "LOSO")):
        preds = {k: leave_one(df, c, lv, role) for k, c in specs.items()}
        rho = {k: stats.spearmanr(p, df.R)[0] for k, p in preds.items()}
        out[f"H2_{name}_rho"] = {k: round(float(v), 3) for k, v in rho.items()}
        if name == "LOTO":
            rng = np.random.default_rng(7); groups = sorted(df.tgt.unique()); deltas = []
            for _ in range(2000):
                g = rng.choice(groups, len(groups), replace=True)
                idx = np.concatenate([df.index[df.tgt == x].values for x in g])
                r = lambda p: stats.spearmanr(p[idx], df.R.values[idx])[0]
                deltas.append(r(preds["full"].values) - r(preds["mmd"].values))
            deltas = np.array(deltas)
            out["H2_delta_rho_full_minus_mmd"] = dict(obs=round(rho["full"] - rho["mmd"], 3),
                                                      ci95=[round(float(np.nanpercentile(deltas, 2.5)), 3), round(float(np.nanpercentile(deltas, 97.5)), 3)],
                                                      p_one_sided=float(np.mean(deltas <= 0)))
            out["H2_full_vs_null_rho"] = round(rho["full"] - rho["null"], 3)
    # ---------------- H3a
    Rk = {(r.src, r.tgt): r.R for r in df.itertuples()}; D1 = {(r.src, r.tgt): r.D1 for r in df.itertuples()}
    agree = n = 0; rows = []
    for s, t in itertools.combinations(sorted(set(df.src)), 2):
        if (s, t) not in Rk: continue
        A = Rk[(s, t)] - Rk[(t, s)]; dD1 = D1[(s, t)] - D1[(t, s)]
        rows.append(dict(s=s, t=t, A=A, dD1=dD1))
        if dD1 != 0: n += 1; agree += np.sign(A) == -np.sign(dD1)
    out["H3a"] = dict(agree=int(agree), n=n, p_one_sided=float(stats.binomtest(int(agree), n, 0.5, alternative="greater").pvalue))
    # ---------------- H3b (all 84 pairs)
    X = design(df, ["D1", "D3", "D4"], lv); X = np.c_[np.ones(len(X)), X]
    b, res, *_ = np.linalg.lstsq(X, df.R.values, rcond=None)
    dof = len(df) - X.shape[1]; s2 = float(((df.R.values - X @ b) ** 2).sum() / dof)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    j = 1 + 2 + lv[1:].index("src_sup") if "src_sup" in lv[1:] else None
    if j is not None:
        coef, s_ = float(b[j]), float(se[j]); tcrit90, tcrit95 = stats.t.ppf(0.95, dof), stats.t.ppf(0.975, dof)
        p_tost = max(stats.t.sf((coef + 0.1) / s_, dof), stats.t.cdf((coef - 0.1) / s_, dof))
        out["H3b"] = dict(coef_src_sup=round(coef, 3), se=round(s_, 3), ci90=[round(coef - tcrit90 * s_, 3), round(coef + tcrit90 * s_, 3)],
                          ci95=[round(coef - tcrit95 * s_, 3), round(coef + tcrit95 * s_, 3)], p_tost=float(p_tost),
                          n_src_sup=int((df.D4 == "src_sup").sum()))
    # ---------------- H4
    R2 = outcome("N2"); Rk2 = {(r.src, r.tgt): r.R for r in R2.itertuples()}
    a1, a2 = [], []
    for s, t in itertools.combinations(sorted(set(df.src)), 2):
        if (s, t) in Rk and (s, t) in Rk2:
            a1.append(abs(Rk[(s, t)] - Rk[(t, s)])); a2.append(abs(Rk2[(s, t)] - Rk2[(t, s)]))
    w = stats.wilcoxon(a1, a2)
    out["H4"] = dict(n=len(a1), median_absA_N1=round(float(np.median(a1)), 3), median_absA_N2=round(float(np.median(a2)), 3),
                     share_N2_lower=round(float(np.mean(np.array(a2) < np.array(a1))), 3), p_two_sided=float(w.pvalue))
    # ---------------- H4, raw errors (added after review): does N2 lower the transfer RMSE itself?
    ps_ = pd.read_csv(os.path.join(RES, "pair_summary.csv"))
    raw = ps_[ps_.model.isin(["M1", "M2"]) & ps_.norm.isin(["N1", "N2"])].pivot_table(index=["src", "tgt"], columns="norm", values="rmse_st").reset_index()
    raw.to_csv(os.path.join(RES, "h4_raw_rmse.csv"), index=False)
    out["H4_raw"] = {b: dict(pairs=int(len(g)), N2_lower=int((g.N2 < g.N1).sum()), median_N1=float(g.N1.median()), median_N2=float(g.N2.median()))
                     for b, g in raw.groupby(raw.src.map(FAM))}
    # ---------------- Holm
    h1 = json.load(open(os.path.join(RES, "h1_results.json")))["primary"]["p"]
    ps = {"H1": h1, "H2": out["H2_delta_rho_full_minus_mmd"]["p_one_sided"], "H3a": out["H3a"]["p_one_sided"],
          "H3b_tost": out.get("H3b", {}).get("p_tost", np.nan), "H4": out["H4"]["p_two_sided"]}
    order = sorted(ps, key=ps.get); adj = {}; run = 0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k])); adj[k] = run
    out["holm"] = {k: dict(p=round(ps[k], 5), p_holm=round(adj[k], 5)) for k in ps}
    # ---------------- risk flag
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    y = (df.R > np.log(2)).astype(int).values; prob = np.full(len(df), np.nan)
    for d in sorted(set(df.tgt)):
        te = (df.tgt == d).values; tr = ((df.src != d) & (df.tgt != d)).values
        Xtr, Xte = design(df[tr], ["D1", "D2", "D3", "D4"], lv)[:, :-1], design(df[te], ["D1", "D2", "D3", "D4"], lv)[:, :-1]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        if len(set(y[tr])) < 2: prob[te] = y[tr].mean(); continue
        clf = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, y[tr]); prob[te] = clf.predict_proba((Xte - mu) / sd)[:, 1]
    nb = {}
    for th in (0.1, 0.2, 0.3, 0.4, 0.5):
        # "deploy" when predicted risk < th; benefit counts avoided risky deployments
        flag = prob >= th; tp = np.sum(flag & (y == 1)); fp = np.sum(flag & (y == 0)); n_ = len(y)
        nb[th] = dict(model=round((tp - fp * th / (1 - th)) / n_, 3), flag_all=round((y.sum() - (n_ - y.sum()) * th / (1 - th)) / n_, 3), flag_none=0.0)
    out["risk"] = dict(n_risky=int(y.sum()), n=len(y), auroc_loto=round(float(roc_auc_score(y, prob)), 3), net_benefit=nb)
    df.assign(pred_loto_full=leave_one(df, specs["full"], lv, "tgt"), risk_prob=prob).to_csv(os.path.join(RES, "h2h4_pairs.csv"), index=False)
    json.dump(out, open(os.path.join(RES, "h2h4_results.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
