"""RUL transfer-direction study (DESIGN_v1, frozen 23 Dec 2026).

Modes
  --prepare   N-CMAPSS: per-flight arrays for 9 subsets + metadata scan (units, flights, flight classes,
              degrading health parameters); C-MAPSS: train files FD001-FD004 -> prep/*.npz, results/data_manifest.json
  --pilot     stop rule S1: in-domain (unit-grouped 5-fold CV) M0/M1/M2 x N1/N2 on FD001 and DS01, 2 seeds,
              timing per fit; leakage asserts (S2) -> results/pilot_*.{csv,json,md}

Env: RTD_SMOKE=1 -> local smoke test (C-MAPSS FD001 from RTD_CMAPSS_DIR, tiny epochs, no N-CMAPSS).
No target labels are used by any normaliser; normalisers are fitted on training units only.
"""
import os, sys, json, glob, time, argparse
import numpy as np

SMOKE = os.environ.get("RTD_SMOKE") == "1"
OUT = os.environ.get("RTD_OUT", "/kaggle/working")
PREP, RES = os.path.join(OUT, "prep"), os.path.join(OUT, "results")
os.makedirs(PREP, exist_ok=True); os.makedirs(RES, exist_ok=True)

CMAPSS_SENS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]     # 14 informative sensors
NC_SUBSETS = {"DS01": "N-CMAPSS_DS01-005.h5", "DS02": "N-CMAPSS_DS02-006.h5", "DS03": "N-CMAPSS_DS03-012.h5",
              "DS04": "N-CMAPSS_DS04.h5", "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5",
              "DS07": "N-CMAPSS_DS07.h5", "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
EXCLUDED = {"DS08d": "N-CMAPSS_DS08d-010.h5"}
CAP = {"cmapss": float(os.environ.get("RTD_CAP_CMAPSS", "125")), "ncmapss": 65.0}   # 130 = sensitivity run
WIN = {"cmapss": 30, "ncmapss": 20}
T0 = time.time()


def log(*a):
    s = f"[{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(os.path.join(RES, "run_log.txt"), "a", encoding="utf-8").write(s + "\n")


def find_file(name):
    roots = [os.environ.get("RTD_CMAPSS_DIR", ""), "/kaggle/input"]
    for r in roots:
        if r and os.path.isdir(r):
            hits = glob.glob(os.path.join(r, "**", name), recursive=True)
            if hits:
                return hits[0]
    return None


# ----------------------------------------------------------------------------------------------- data
def prep_cmapss(fd):
    p = find_file(f"train_{fd}.txt")
    if p is None:
        return None, {"missing": True}
    a = np.loadtxt(p)
    unit, cyc = a[:, 0].astype(int), a[:, 1].astype(int)
    W = a[:, 2:5]                                    # 3 operating settings
    X = a[:, [4 + s for s in CMAPSS_SENS]]           # sensors s1..s21 are columns 5..25
    units = {}
    for u in np.unique(unit):
        m = unit == u
        o = np.argsort(cyc[m])
        c = cyc[m][o]
        units[f"u{u}"] = dict(X=X[m][o].astype(np.float32), W=W[m][o].astype(np.float32),
                              y=(c.max() - c).astype(np.float32), cycle=c.astype(np.int32))
    ncond = int(len(np.unique(np.round(W[:, 0]), axis=0)))
    info = dict(file=os.path.basename(p), n_units=len(units), rows=int(len(a)),
                life_range=[int(min(len(u["y"]) for u in units.values())), int(max(len(u["y"]) for u in units.values()))],
                n_conditions_approx=ncond)
    return units, info


def prep_ncmapss(ds, fname):
    import h5py
    p = find_file(fname)
    if p is None:
        return None, {"missing": True}
    units, info = {}, {"file": fname, "size_bytes": os.path.getsize(p)}
    with h5py.File(p, "r") as f:
        dec = lambda v: [x.decode() if isinstance(x, bytes) else str(x) for x in v]
        info["A_var"], info["W_var"], info["X_s_var"] = dec(f["A_var"][()]), dec(f["W_var"][()]), dec(f["X_s_var"][()])
        info["T_var"] = dec(f["T_var"][()]) if "T_var" in f else []
        degr = {}
        for part in ("dev", "test"):
            A = f[f"A_{part}"][()]
            W = f[f"W_{part}"][()].astype(np.float64)
            X = f[f"X_s_{part}"][()].astype(np.float64)
            Y = f[f"Y_{part}"][()].astype(np.float64).ravel()
            T = f[f"T_{part}"][()].astype(np.float64) if f"T_{part}" in f else None
            key = A[:, 0] * 100000 + A[:, 1]
            if np.any(np.diff(key) < 0):
                o = np.argsort(key, kind="stable"); A, W, X, Y, key = A[o], W[o], X[o], Y[o], key[o]
                T = T[o] if T is not None else None
            st = np.r_[0, np.flatnonzero(np.diff(key) != 0) + 1]
            cnt = np.diff(np.r_[st, len(key)]).astype(np.float64)[:, None]
            Xm = np.add.reduceat(X, st, axis=0) / cnt
            Wm = np.add.reduceat(W, st, axis=0) / cnt
            Wsd = np.sqrt(np.maximum(np.add.reduceat(W ** 2, st, axis=0) / cnt - Wm ** 2, 0))
            Ym = np.add.reduceat(Y, st) / cnt.ravel()
            Tm = np.add.reduceat(T, st, axis=0) / cnt if T is not None else None
            u_of, c_of, fc_of = A[st, 0].astype(int), A[st, 1].astype(int), A[st, 2].astype(int)
            for u in np.unique(u_of):
                s = u_of == u
                units[f"u{u}"] = dict(X=Xm[s].astype(np.float32), W=Wm[s].astype(np.float32), Wsd=Wsd[s].astype(np.float32),
                                      y=Ym[s].astype(np.float32),
                                      cycle=c_of[s].astype(np.int32), fc=fc_of[s].astype(np.int8), role=part)
                if Tm is not None:   # change of each health parameter from first to last flight
                    degr[f"u{u}"] = (Tm[s][-1] - Tm[s][0]).tolist()
            del A, W, X, Y, T
    if degr and info["T_var"]:
        d = np.abs(np.array(list(degr.values())))
        info["health_param_mean_abs_change"] = dict(zip(info["T_var"], np.round(d.mean(0), 5).tolist()))
        info["degrading_health_params"] = [v for v, x in zip(info["T_var"], d.mean(0)) if x > 1e-3]
    info.update(n_dev=sum(u["role"] == "dev" for u in units.values()), n_test=sum(u["role"] == "test" for u in units.values()),
                flights_total=int(sum(len(u["y"]) for u in units.values())),
                life_range=[int(min(len(u["y"]) for u in units.values())), int(max(len(u["y"]) for u in units.values()))],
                flight_classes=sorted({int(c) for u in units.values() for c in np.unique(u["fc"])}),
                rul_at_first_flight=sorted({round(float(u["y"][0]), 1) for u in units.values()}))
    return units, info


def save_units(name, units):
    arrs = {}
    for k, u in units.items():
        for f, v in u.items():
            if isinstance(v, np.ndarray):
                arrs[f"{k}|{f}"] = v
            else:
                arrs[f"{k}|{f}"] = np.array(v)
    np.savez_compressed(os.path.join(PREP, f"{name}.npz"), **arrs)


def load_units(name):
    z = np.load(os.path.join(PREP, f"{name}.npz"), allow_pickle=False)
    units = {}
    for key in z.files:
        k, f = key.split("|")
        units.setdefault(k, {})[f] = z[key]
    return units


def prepare():
    man = {}
    for fd in (["FD001"] if SMOKE else ["FD001", "FD002", "FD003", "FD004"]):
        units, info = prep_cmapss(fd)
        man[fd] = info
        if units: save_units(fd, units)
        log("prepared", fd, info)
    if not SMOKE:
        for ds, fn in NC_SUBSETS.items():
            try:
                units, info = prep_ncmapss(ds, fn)
            except Exception as e:      # stop rule S3: record and continue
                units, info = None, {"error": repr(e)}
            man[ds] = info
            if units: save_units(ds, units)
            log("prepared", ds, {k: info.get(k) for k in ("n_dev", "n_test", "life_range", "flight_classes",
                                                          "degrading_health_params", "missing", "error")})
        for ds, fn in EXCLUDED.items():
            p = find_file(fn); opens = None
            if p:
                try:
                    import h5py
                    with h5py.File(p, "r") as f: opens = sorted(f.keys())[:5]
                except Exception as e:
                    opens = f"does not open: {e!r}"[:200]
            man[ds] = {"excluded_by_design": True, "present": bool(p), "opens": opens}
            log("excluded", ds, man[ds])
    json.dump(man, open(os.path.join(RES, "data_manifest.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------- normalisation
# DEV-3: a setting whose source standard deviation is below this physical tolerance does not vary in the source
# (measurement jitter only). It is set to 0 for every unit, source and target. Uses source data only.
# C-MAPSS: altitude (kft), Mach, TRA. N-CMAPSS: altitude (ft), Mach, TRA, T2.
SETTING_TOL = {"cmapss": np.array([0.5, 0.01, 1.0]), "ncmapss": np.array([500.0, 0.01, 1.0, 1.0])}


def dead_settings(units, family):
    W = np.vstack([u["W"] for u in units]).astype(np.float64)
    return W.std(0) < SETTING_TOL[family]


class N1:
    """Global min-max on training units (sensors and settings). RUL-DiT protocol."""
    def __init__(self, family): self.family = family
    def fit(self, units):
        self.dead = dead_settings(units, self.family)
        Z = np.vstack([np.c_[u["X"], u["W"]] for u in units])
        self.lo, self.hi = Z.min(0), Z.max(0); return self
    def transform(self, u):
        Z = np.c_[u["X"], u["W"]]
        out = ((Z - self.lo) / np.where(self.hi > self.lo, self.hi - self.lo, 1.0)).astype(np.float32)
        out[:, u["X"].shape[1]:][:, self.dead] = 0.0
        return out


class N2:
    """Operating-condition-wise z-score of sensors, fitted on training units only.
    C-MAPSS: k-means on settings (k=6 if the source has >1 condition, else 1).
    N-CMAPSS: tertile bins of per-flight altitude x Mach x TRA (source quantiles); bins with < 20 source flights
    fall back to global source statistics. Target rows are assigned to the nearest source cluster / source bin."""
    def __init__(self, family): self.family = family
    def fit(self, units):
        X = np.vstack([u["X"] for u in units]); W = np.vstack([u["W"] for u in units]).astype(np.float64)
        self.wmu, self.wsd = W.mean(0), W.std(0) + 1e-9
        self.gmu, self.gsd = X.mean(0), X.std(0) + 1e-9
        self.dead = dead_settings(units, self.family)
        self.stats = {}
        if self.family == "cmapss":
            from sklearn.cluster import KMeans
            k = 6 if len(np.unique(np.round(W[:, 0]))) > 1 else 1
            self.km = KMeans(n_clusters=k, n_init=10, random_state=0).fit((W - self.wmu) / self.wsd)
            lab = self.km.labels_
        else:
            self.edges = [np.quantile(W[:, j], [1 / 3, 2 / 3]) for j in range(3)]   # alt, Mach, TRA
            lab = self._bins(W)
        for c in np.unique(lab):
            m = lab == c
            if m.sum() >= 20:   # DEV-2: bin SD floored at 1 % of the source global SD (near-constant sensor in a bin)
                self.stats[int(c)] = (X[m].mean(0), np.maximum(X[m].std(0), 0.01 * self.gsd))
        return self
    def _bins(self, W):
        b = [np.digitize(W[:, j], self.edges[j]) for j in range(3)]
        return b[0] * 9 + b[1] * 3 + b[2]
    def labels(self, u):
        W = u["W"].astype(np.float64)
        return self.km.predict((W - self.wmu) / self.wsd) if self.family == "cmapss" else self._bins(W)
    def transform(self, u):
        lab = self.labels(u); X = u["X"].astype(np.float64); out = np.empty_like(X)
        for i, c in enumerate(lab):
            mu, sd = self.stats.get(int(c), (self.gmu, self.gsd))
            out[i] = (X[i] - mu) / sd
        Wz = (u["W"] - self.wmu) / self.wsd
        Wz[:, self.dead] = 0.0
        return np.c_[out, Wz].astype(np.float32)


class Baseline:
    """DEV-1 (approved 23 Dec 2026), N-CMAPSS only. Ridge regression of the per-flight sensor means on the
    per-flight W mean, W SD and flight class, fitted on the first 10 flights of the TRAINING units only
    (healthy reference, as in PM-07). Sensors are replaced by residual / residual SD (SD from all training flights)."""
    def fit(self, units):
        from sklearn.linear_model import Ridge
        Z = np.vstack([self._z(u)[:10] for u in units]); X = np.vstack([u["X"][:10] for u in units]).astype(np.float64)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.reg = Ridge(alpha=1.0).fit((Z - self.mu) / self.sd, X)
        R = np.vstack([self._res(u) for u in units]); self.rsd = R.std(0) + 1e-9
        return self
    @staticmethod
    def _z(u):
        fc = np.eye(4)[np.clip(u["fc"].astype(int), 0, 3)]
        return np.c_[u["W"], u["Wsd"], fc].astype(np.float64)
    def _res(self, u):
        return u["X"].astype(np.float64) - self.reg.predict((self._z(u) - self.mu) / self.sd)
    def apply(self, u):
        v = dict(u); v["X"] = (self._res(u) / self.rsd).astype(np.float32); return v


def make_norm(nname, family, units_list):
    """Returns (norm, prep) where prep maps a unit to the corrected unit (identity for C-MAPSS)."""
    if family == "ncmapss":
        bl = Baseline().fit(units_list); prep = bl.apply
    else:
        prep = lambda u: u
    pre = [prep(u) for u in units_list]
    norm = (N1(family) if nname == "N1" else N2(family)).fit(pre)
    return norm, prep


# ---------------------------------------------------------------------------------- windows + models
def windows(Z, y, L, cap):
    """One window per cycle; early cycles edge-padded with the first row. Target = min(RUL, cap)."""
    pad = np.vstack([np.repeat(Z[:1], L - 1, 0), Z])
    idx = np.arange(len(Z))[:, None] + np.arange(L)[None, :]
    return pad[idx], np.minimum(y, cap).astype(np.float32), y.astype(np.float32)


def build(units, keys, norm, L, cap, prep=lambda u: u):
    Ws, ys, yt, uid = [], [], [], []
    for k in keys:
        w, yc, yr = windows(norm.transform(prep(units[k])), units[k]["y"], L, cap)
        Ws.append(w); ys.append(yc); yt.append(yr); uid += [k] * len(yc)
    return np.concatenate(Ws), np.concatenate(ys), np.concatenate(yt), np.array(uid)


def summ(W):
    n = W.shape[1]; t = np.arange(n) - (n - 1) / 2
    slope = (W * t[None, :, None]).sum(1) / (t ** 2).sum()
    return np.c_[W[:, -1], W.mean(1), slope, W.std(1)]


def fit(model, tr, va, cap, seed):
    """Train on source windows tr=(W, y_capped, y_raw, uid); early stopping on source validation va only.
    Returns (predict(W) -> clipped RUL predictions, info dict)."""
    thr = int(os.environ.get("RTD_THREADS", "4"))
    if model == "M0":
        c = float(tr[1].mean())
        return (lambda W: np.full(len(W), c, dtype=np.float32)), {}
    if model == "M1":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                              n_jobs=thr, verbose=-1)
        m.fit(summ(tr[0]), tr[1], eval_set=[(summ(va[0]), va[1])], callbacks=[lgb.early_stopping(50, verbose=False)])
        return (lambda W: np.clip(m.predict(summ(W)), 0, cap).astype(np.float32)), {"iters": int(m.best_iteration_ or 0)}
    if model in ("M2", "M3"):
        import torch, torch.nn as nn
        torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(thr)
        C = tr[0].shape[2]
        if model == "M2":     # small 1D-CNN, 3 conv layers
            net = nn.Sequential(nn.Conv1d(C, 48, 5, padding=2), nn.ReLU(), nn.Conv1d(48, 48, 5, padding=2), nn.ReLU(),
                                nn.Conv1d(48, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                nn.Linear(32, 1))
            T = lambda W: torch.from_numpy(np.ascontiguousarray(W.transpose(0, 2, 1)))
        else:                 # small LSTM, 1 layer, 32 units, last hidden state
            class LSTMNet(nn.Module):
                def __init__(s):
                    super().__init__(); s.rnn = nn.LSTM(C, 32, batch_first=True); s.out = nn.Linear(32, 1)
                def forward(s, x):
                    _, (h, _) = s.rnn(x); return s.out(h[-1])
            net = LSTMNet()
            T = lambda W: torch.from_numpy(np.ascontiguousarray(W))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        def raw(W):
            net.eval()
            with torch.no_grad():
                if len(W) == 0: return np.zeros(0, np.float32)
                return np.concatenate([net(T(W[i:i + 8192])).squeeze(1).numpy() for i in range(0, len(W), 8192)])
        Xtr, ytr = T(tr[0]), torch.from_numpy(tr[1] / cap)
        best, bad, state, ep = 1e9, 0, None, 0
        for ep in range(2 if SMOKE else 40):
            net.train(); perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), 256):
                b = perm[i:i + 256]; opt.zero_grad()
                loss = ((net(Xtr[b]).squeeze(1) - ytr[b]) ** 2).mean(); loss.backward(); opt.step()
            v = float(np.mean((raw(va[0]) - va[1] / cap) ** 2))
            if not np.isfinite(v): v = np.inf          # DEV-2: a non-finite validation loss never counts as best
            if state is None or v < best - 1e-6: best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 5: break
        net.load_state_dict(state)
        return (lambda W: np.clip(raw(W) * cap, 0, cap).astype(np.float32)), \
               {"epochs": ep + 1, "params": sum(x.numel() for x in net.parameters())}
    raise ValueError(model)


def fit_predict(model, tr, va, te, cap, seed):
    pred, info = fit(model, tr, va, cap, seed)
    return pred(te[0]), info


def nasa_score(y, p):
    d = p - y
    return float(np.mean(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def metrics(yc, p):
    return dict(rmse=float(np.sqrt(np.mean((p - yc) ** 2))), mae=float(np.mean(np.abs(p - yc))), nasa=nasa_score(yc, p))


# ---------------------------------------------------------------------------------------------- pilot
def unit_folds(keys, k, seed):
    rng = np.random.default_rng(seed); ks = np.array(sorted(keys)); rng.shuffle(ks)
    return [list(ks[i::k]) for i in range(k)]


def in_domain_cv(name, family, models, norms, seeds, k=5):
    units = load_units(name); keys = list(units)
    L, cap = WIN[family], CAP[family]
    rows = []
    for seed in seeds:
        folds = unit_folds(keys, k, 1000 + seed)
        for fi, te_keys in enumerate(folds):
            rest = [x for x in keys if x not in te_keys]
            rng = np.random.default_rng(seed * 31 + fi); r = np.array(rest); rng.shuffle(r)
            nva = max(1, int(round(0.2 * len(r)))); va_keys, tr_keys = list(r[:nva]), list(r[nva:])
            assert not (set(tr_keys) & set(va_keys)) and not (set(tr_keys) & set(te_keys)) and not (set(va_keys) & set(te_keys))  # S2
            for nname in norms:
                norm, prep = make_norm(nname, family, [units[x] for x in tr_keys])   # S2: training units only
                tr, va, te = (build(units, ks, norm, L, cap, prep) for ks in (tr_keys, va_keys, te_keys))
                for model in models:
                    t = time.time()
                    p, extra = fit_predict(model, tr, va, te, cap, seed)
                    rows.append(dict(domain=name, seed=seed, fold=fi, norm=nname, model=model, n_train_units=len(tr_keys),
                                     n_test_units=len(te_keys), n_test_windows=len(p), fit_s=round(time.time() - t, 2),
                                     **metrics(te[1], p), **extra))
                    log(name, f"seed{seed} fold{fi}", nname, model, f"rmse={rows[-1]['rmse']:.2f}", f"{rows[-1]['fit_s']}s")
    return rows


def age_diagnostic(name, family):
    """Diagnostic only (not a design model): RUL predicted from flight/cycle number via mean life of training units."""
    units = load_units(name); keys = sorted(units); cap = CAP[family]; out = []
    for fi, te_keys in enumerate(unit_folds(keys, 5, 1000)):
        tr = [x for x in keys if x not in te_keys]
        mean_life = np.mean([len(units[x]["y"]) for x in tr])
        for x in te_keys:
            c = np.arange(len(units[x]["y"]))
            out.append((np.minimum(units[x]["y"], cap), np.clip(mean_life - 1 - c, 0, cap)))
    y = np.concatenate([a for a, _ in out]); p = np.concatenate([b for _, b in out])
    return metrics(y, p)


def pilot():
    import pandas as pd
    seeds = [0] if SMOKE else [0, 1]
    domains = [("FD001", "cmapss")] + ([] if SMOKE else [("DS01", "ncmapss")])
    rows = []
    for name, fam in domains:
        if not os.path.exists(os.path.join(PREP, f"{name}.npz")):
            log("MISSING", name); continue
        rows += in_domain_cv(name, fam, ["M0", "M1", "M2"], ["N1", "N2"], seeds)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "pilot_folds.csv"), index=False)
    agg = df.groupby(["domain", "norm", "model"]).agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), mae=("mae", "mean"),
                                                      nasa=("nasa", "mean"), fit_s=("fit_s", "mean")).round(3).reset_index()
    agg.to_csv(os.path.join(RES, "pilot_summary.csv"), index=False)
    age = {n: age_diagnostic(n, f) for n, f in domains if os.path.exists(os.path.join(PREP, f"{n}.npz"))}
    # stop rule S1 thresholds (DESIGN_v1 §9): FD001 RMSE <= 20 (cap 125); DS01 near PM-07 grouped values (~8.5-11) -> <= 12
    thr = {"FD001": 20.0, "DS01": 12.0}
    s1 = {}
    for d, t in thr.items():
        sub = agg[(agg.domain == d) & agg.model.isin(["M1", "M2"])]
        if len(sub): s1[d] = dict(threshold=t, best=float(sub.rmse.min()), pass_all=bool((sub.rmse <= t).all()),
                                  values={f"{r.model}/{r.norm}": float(r.rmse) for r in sub.itertuples()})
    # timing -> compute estimate for the main run (DESIGN_v1 §10)
    tim = df.groupby(["domain", "model"]).fit_s.mean().round(2).to_dict()
    tim = {f"{a}/{b}": v for (a, b), v in tim.items()}
    json.dump(dict(S1=s1, age_diagnostic=age, mean_fit_seconds=tim, n_fits=len(df), wall_s=round(time.time() - T0)),
              open(os.path.join(RES, "pilot_check.json"), "w"), indent=1)
    try:
        tab = agg.to_markdown(index=False)
    except Exception:
        tab = "```\n" + agg.to_string(index=False) + "\n```"
    md = ["# Pilot (stop rule S1)", "", tab, "", "## S1", "```", json.dumps(s1, indent=1), "```",
          "", "## Age diagnostic (not a design model)", "```", json.dumps(age, indent=1), "```",
          "", "## Mean seconds per fit", "```", json.dumps(tim, indent=1), "```"]
    open(os.path.join(RES, "pilot_summary.md"), "w").write("\n".join(md))
    log("PILOT DONE", json.dumps(s1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prepare", action="store_true"); ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.prepare: prepare()
    if a.pilot: pilot()
