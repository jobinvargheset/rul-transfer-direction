"""H1 (direction asymmetry) and stop rule S4. Reading fixed in DEVIATIONS.md CLAR-1 before results were viewed.
Input: results/rmse_long.csv from rtd_main.py --collect. Usage: python analysis_h1.py <results_dir>"""
import sys, os, json, itertools
import numpy as np, pandas as pd

RES = sys.argv[1]
df = pd.read_csv(os.path.join(RES, "rmse_long.csv"))
BLOCK = lambda d: "cmapss" if d.startswith("FD") else "ncmapss"
NPERM = 10_000
rng = np.random.default_rng(20261223)


def seed_R(model, norm):
    tr = df[(df.kind == "tr") & (df.model == model) & (df.norm == norm)]
    ref_norm = "N1" if norm == "N3" else norm
    cv = df[(df.kind == "cv") & (df.model == model) & (df.norm == ref_norm)][["tgt", "seed", "rmse"]].rename(columns={"rmse": "rmse_tt"})
    m = tr.merge(cv, on=["tgt", "seed"])
    m["R"] = np.log(m.rmse / m.rmse_tt)
    return m


def A_matrix(m):
    """Returns pairs list, A array (pairs x seeds)."""
    R = {(r.src, r.tgt, r.seed): r.R for r in m.itertuples()}
    doms = sorted(set(m.src) | set(m.tgt)); seeds = sorted(m.seed.unique()); pairs, A = [], []
    for s, t in itertools.combinations(doms, 2):
        if BLOCK(s) != BLOCK(t): continue
        if all((s, t, k) in R and (t, s, k) in R for k in seeds):
            pairs.append((s, t)); A.append([R[(s, t, k)] - R[(t, s, k)] for k in seeds])
    return pairs, np.array(A)


def T_stat(A): return float((A.mean(1) ** 2).sum())


def signflip_p(As):
    """As: list of (pairs x seeds) arrays pooled into one statistic."""
    T0 = sum(T_stat(A) for A in As); ge = 0
    for _ in range(NPERM):
        T = sum(T_stat(A * rng.choice([-1, 1], size=A.shape)) for A in As)
        ge += T >= T0
    return T0, (ge + 1) / (NPERM + 1)


def additive_antisym(m, block):
    """Secondary: antisymmetric residual of R_bar ~ source + target within one block, with seed-level sign-flip null."""
    sub = m[m.src.map(BLOCK) == block]; doms = sorted(set(sub.src) | set(sub.tgt)); seeds = sorted(sub.seed.unique())
    Rk = {(r.src, r.tgt, r.seed): r.R for r in sub.itertuples()}
    cells = [(s, t) for s in doms for t in doms if s != t]
    X = np.zeros((len(cells), 2 * len(doms))); idx = {d: i for i, d in enumerate(doms)}
    for i, (s, t) in enumerate(cells): X[i, idx[s]] = 1; X[i, len(doms) + idx[t]] = 1
    Rs = np.array([[Rk[(s, t, k)] for k in seeds] for s, t in cells])           # cells x seeds
    pos = {c: i for i, c in enumerate(cells)}; up = [(s, t) for s, t in cells if s < t]
    def stat(Rs_):
        y = Rs_.mean(1); beta = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ beta
        return float(sum(((e[pos[(s, t)]] - e[pos[(t, s)]]) / 2) ** 2 for s, t in up))
    # DEV-5: swapping raw R also swaps the source and target effects and inflates the null. Flip the signs of the
    # seed deviations of the antisymmetric residual instead, so the null holds seed noise only.
    T0 = stat(Rs)
    E = Rs - X @ np.linalg.lstsq(X, Rs, rcond=None)[0]
    A = np.array([(E[pos[(s, t)]] - E[pos[(t, s)]]) / 2 for s, t in up])      # pairs x seeds
    dev = A - A.mean(1, keepdims=True); ge = 0
    for _ in range(NPERM):
        ge += float(((dev * rng.choice([-1, 1], size=dev.shape)).mean(1) ** 2).sum()) >= T0
    return T0, (ge + 1) / (NPERM + 1)


out = {"primary": {}, "per_model_block": [], "additive_antisym": [], "pair_A": []}
Aprim = []
for model in ["M1", "M2"]:
    m = seed_R(model, "N1"); pairs, A = A_matrix(m); Aprim.append(A)
out["primary"]["T"], out["primary"]["p"] = signflip_p(Aprim)
out["primary"]["n_pairs_per_model"] = [len(a) for a in Aprim]
for model in ["M1", "M2", "M3"]:
    for norm in ["N1", "N2", "N3"]:
        m = seed_R(model, norm); pairs, A = A_matrix(m)
        for block in ["cmapss", "ncmapss"]:
            sel = [i for i, p in enumerate(pairs) if BLOCK(p[0]) == block]; Ab = A[sel]
            T, p = signflip_p([Ab]) if norm == "N1" else (T_stat(Ab), np.nan)
            seed_sd = float(np.sqrt(np.mean(Ab.var(1, ddof=1))))
            out["per_model_block"].append(dict(model=model, norm=norm, block=block, n_pairs=len(sel), T=round(T, 3), p=p,
                                               median_absA=round(float(np.median(np.abs(Ab.mean(1)))), 3),
                                               mean_seed_sd_A=round(seed_sd, 3),
                                               share_pairs_absA_gt_2se=round(float(np.mean(np.abs(Ab.mean(1)) > 2 * Ab.std(1, ddof=1) / np.sqrt(Ab.shape[1]))), 3)))
            if norm == "N1":
                for (s, t), a in zip([pairs[i] for i in sel], Ab):
                    out["pair_A"].append(dict(model=model, s=s, t=t, A=round(float(a.mean()), 3), sd=round(float(a.std(ddof=1)), 3)))
        if norm == "N1" and model in ("M1", "M2"):
            for block in ["cmapss", "ncmapss"]:
                T, p = additive_antisym(m, block)
                out["additive_antisym"].append(dict(model=model, block=block, T=round(T, 4), p=p))
out["S4_stop"] = bool(out["primary"]["p"] >= 0.05)
json.dump(out, open(os.path.join(RES, "h1_results.json"), "w"), indent=1)
pd.DataFrame(out["per_model_block"]).to_csv(os.path.join(RES, "h1_per_model_block.csv"), index=False)
pd.DataFrame(out["pair_A"]).to_csv(os.path.join(RES, "h1_pair_A.csv"), index=False)
print(json.dumps(out["primary"]), "S4 stop:", out["S4_stop"])
print(pd.DataFrame(out["per_model_block"]).to_string(index=False))
print(pd.DataFrame(out["additive_antisym"]).to_string(index=False))
