"""E1 cross-dataset arm (exploratory; choices in DEVIATIONS.md CLAR-3). Uses rtd.py for windows, models, folds.
Modes: --prepare (common-feature arrays -> prep/E1_<dom>.npz), --plan, --work N, --collect, --resume_from DIR"""
import os, sys, json, glob, time, argparse, shutil
import numpy as np
import rtd
from rtd import windows, fit, unit_folds, find_file, log, RES, PREP

DOMS = ["FD001", "FD002", "FD003", "FD004", "DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
NC = {"DS01": "N-CMAPSS_DS01-005.h5", "DS02": "N-CMAPSS_DS02-006.h5", "DS03": "N-CMAPSS_DS03-012.h5",
      "DS04": "N-CMAPSS_DS04.h5", "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5", "DS07": "N-CMAPSS_DS07.h5",
      "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
SENS = ["T24", "T30", "T50", "P2", "P15", "Ps30", "Nf", "Nc"]
CM_COL = {"T24": 2, "T30": 3, "T50": 4, "P2": 5, "P15": 6, "Ps30": 11, "Nf": 8, "Nc": 9}   # sensor s_i -> column 4+i
MODELS, SEEDS, L, CAP = ["M1", "M2"], [0, 1, 2, 3, 4], 20, 1.0
if os.environ.get("RTD_SUBSET"):
    _d, _m, _s = os.environ["RTD_SUBSET"].split(";"); DOMS = _d.split(","); MODELS = _m.split(","); SEEDS = [int(x) for x in _s.split(",")]
JOBS = os.path.join(RES, "e1_jobs"); TGT = os.path.join(RES, "e1_targets")
os.makedirs(JOBS, exist_ok=True); os.makedirs(TGT, exist_ok=True)
HOURS = float(os.environ.get("RTD_HOURS", "10.5")); T_START = float(os.environ.get("RTD_T0", time.time()))


def frac(y): return (y / (y[0] + 1.0)).astype(np.float32)


def prepare():
    man = {}
    for d in DOMS:
        units = {}
        if d.startswith("FD"):
            p = find_file(f"train_{d}.txt")
            if p is None: man[d] = "missing"; continue
            a = np.loadtxt(p); u_, c_ = a[:, 0].astype(int), a[:, 1].astype(int)
            W = np.c_[a[:, 2] * 1000.0, a[:, 3], a[:, 4]]; X = a[:, [4 + CM_COL[s] for s in SENS]]
            for u in np.unique(u_):
                m = u_ == u; o = np.argsort(c_[m]); c = c_[m][o]; y = (c.max() - c).astype(np.float32)
                units[f"u{u}"] = dict(X=X[m][o].astype(np.float32), W=W[m][o].astype(np.float32), y=y, f=frac(y))
        else:
            import h5py
            p = find_file(NC[d])
            if p is None: man[d] = "missing"; continue
            with h5py.File(p, "r") as f:
                xv = [x.decode() if isinstance(x, bytes) else str(x) for x in f["X_s_var"][()]]
                wv = [x.decode() if isinstance(x, bytes) else str(x) for x in f["W_var"][()]]
                xi = [xv.index(s) for s in SENS]; wi = [wv.index(s) for s in ("alt", "Mach", "TRA")]
                for part in ("dev", "test"):
                    A = f[f"A_{part}"][()]; W = f[f"W_{part}"][()][:, wi].astype(np.float64)
                    X = f[f"X_s_{part}"][()][:, xi].astype(np.float64); Y = f[f"Y_{part}"][()].astype(np.float64).ravel()
                    key = A[:, 0] * 100000 + A[:, 1]
                    if np.any(np.diff(key) < 0):
                        o = np.argsort(key, kind="stable"); A, W, X, Y, key = A[o], W[o], X[o], Y[o], key[o]
                    st = np.r_[0, np.flatnonzero(np.diff(key) != 0) + 1]; cnt = np.diff(np.r_[st, len(key)]).astype(np.float64)[:, None]
                    Xm = np.add.reduceat(X, st, 0) / cnt; Wm = np.add.reduceat(W, st, 0) / cnt; Ym = np.add.reduceat(Y, st) / cnt.ravel()
                    uo = A[st, 0].astype(int)
                    for u in np.unique(uo):
                        s = uo == u; y = Ym[s].astype(np.float32)
                        units[f"u{u}"] = dict(X=Xm[s].astype(np.float32), W=Wm[s].astype(np.float32), y=y, f=frac(y))
                    del A, W, X, Y
        np.savez_compressed(os.path.join(PREP, f"E1_{d}.npz"), **{f"{k}|{f}": v for k, u in units.items() for f, v in u.items()})
        man[d] = dict(n_units=len(units), alt_range=[float(min(u["W"][:, 0].min() for u in units.values())),
                                                      float(max(u["W"][:, 0].max() for u in units.values()))],
                      frac_first=[float(min(u["f"][0] for u in units.values())), float(max(u["f"][0] for u in units.values()))])
        log("E1 prepared", d, man[d])
    json.dump(man, open(os.path.join(RES, "e1_manifest.json"), "w"), indent=1)


_U = {}
def units_of(d):
    if d not in _U:
        z = np.load(os.path.join(PREP, f"E1_{d}.npz")); u = {}
        for key in z.files:
            k, f = key.split("|"); u.setdefault(k, {})[f] = z[key]
        _U[d] = u
    return _U[d]


class Norm:
    """Condition baseline (ridge on settings, first 10 cycles of source training units) + N1 min-max."""
    def fit(self, us):
        from sklearn.linear_model import Ridge
        W = np.vstack([u["W"] for u in us]).astype(np.float64); self.wm, self.ws = W.mean(0), W.std(0) + 1e-9
        Wh = np.vstack([u["W"][:10] for u in us]).astype(np.float64); Xh = np.vstack([u["X"][:10] for u in us]).astype(np.float64)
        self.reg = Ridge(alpha=1.0).fit((Wh - self.wm) / self.ws, Xh)
        R = np.vstack([self._res(u) for u in us]); self.rsd = R.std(0) + 1e-9
        self.dead = W.std(0) < np.array([500.0, 0.01, 1.0])          # DEV-3 (altitude in feet here)
        Z = np.vstack([self._z(u) for u in us]); self.lo, self.hi = Z.min(0), Z.max(0); return self
    def _res(self, u): return u["X"].astype(np.float64) - self.reg.predict((u["W"].astype(np.float64) - self.wm) / self.ws)
    def _z(self, u): return np.c_[self._res(u) / self.rsd, u["W"]]
    def transform(self, u):
        out = ((self._z(u) - self.lo) / np.where(self.hi > self.lo, self.hi - self.lo, 1.0)).astype(np.float32)
        out[:, u["X"].shape[1]:][:, self.dead] = 0.0
        return out


def build(units, keys, norm):
    Ws, ys = [], []
    for k in keys:
        w, yc, _ = windows(norm.transform(units[k]), units[k]["f"], L, CAP); Ws.append(w); ys.append(yc)
    y = np.concatenate(ys); return np.concatenate(Ws), y, y, None


def jid(j): return f"{j['kind']}_{j['dom']}_{j['model']}_s{j['seed']}"


def plan():
    avail = [d for d in DOMS if os.path.exists(os.path.join(PREP, f"E1_{d}.npz"))]
    jobs = [dict(kind=k, dom=d, model=m, seed=s, cost=(0 if d.startswith("DS") else 1) + (m == "M2"))
            for m in MODELS for d in avail for s in SEEDS for k in ("tr", "cv")]
    jobs.sort(key=lambda j: j["cost"]); json.dump(jobs, open(os.path.join(RES, "e1_jobs.json"), "w"))
    for d in avail:
        u = units_of(d); ks = sorted(u)
        np.savez_compressed(os.path.join(TGT, f"{d}.npz"), y=np.concatenate([u[k]["f"] for k in ks]),
                            uid=np.concatenate([[k] * len(u[k]["f"]) for k in ks]).astype("U8"))
    log("E1 planned", len(jobs), "jobs over", avail)


def run_job(j):
    out = os.path.join(JOBS, jid(j) + ".npz")
    if os.path.exists(out): return jid(j), "skip", 0.0
    if (time.time() - T_START) / 3600 > HOURS: return jid(j), "time", 0.0
    t0 = time.time(); d = j["dom"]; units = units_of(d); keys = sorted(units); res = {}; info = {}
    if j["kind"] == "tr":
        rng = np.random.default_rng(10_000 + j["seed"]); r = np.array(keys); rng.shuffle(r)
        nva = max(1, int(round(0.2 * len(r)))); va, tr = list(r[:nva]), list(r[nva:]); assert not set(tr) & set(va)
        norm = Norm().fit([units[k] for k in tr])
        pred, info = fit(j["model"], build(units, tr, norm), build(units, va, norm), CAP, j["seed"])
        for t in DOMS:
            if t == d or not os.path.exists(os.path.join(PREP, f"E1_{t}.npz")): continue
            tu = units_of(t); res[t] = pred(build(tu, sorted(tu), norm)[0])
    else:
        off = np.cumsum([0] + [len(units[k]["f"]) for k in keys]); pos = dict(zip(keys, off[:-1]))
        oof = np.full(off[-1], np.nan, np.float32)
        for fi, te in enumerate(unit_folds(keys, 5, 1000 + j["seed"])):
            rest = [x for x in keys if x not in te]; rng = np.random.default_rng(j["seed"] * 31 + fi); r = np.array(rest); rng.shuffle(r)
            nva = max(1, int(round(0.2 * len(r)))); va, tr = list(r[:nva]), list(r[nva:])
            norm = Norm().fit([units[k] for k in tr])
            pred, inf = fit(j["model"], build(units, tr, norm), build(units, va, norm), CAP, j["seed"]); info[f"fold{fi}"] = inf
            for k in te:
                p = pred(build(units, [k], norm)[0]); oof[pos[k]:pos[k] + len(p)] = p
        assert not np.isnan(oof).any(); res[d] = oof
    np.savez_compressed(out + ".tmp.npz", **res); os.replace(out + ".tmp.npz", out)
    json.dump(dict(job=j, info=info, seconds=round(time.time() - t0, 2)), open(out[:-4] + ".json", "w"))
    return jid(j), "done", time.time() - t0


def _init(): os.environ["RTD_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"


def work(n):
    from concurrent.futures import ProcessPoolExecutor
    jobs = json.load(open(os.path.join(RES, "e1_jobs.json")))
    todo = [j for j in jobs if not os.path.exists(os.path.join(JOBS, jid(j) + ".npz"))]
    log(f"E1 work: {len(todo)} of {len(jobs)} jobs"); done = 0
    with ProcessPoolExecutor(n, initializer=_init) as ex:
        for name, st, sec in ex.map(run_job, todo, chunksize=1):
            if st == "done":
                done += 1
                if done % 20 == 0 or sec > 300: log(f"E1 {done} done; last {name} {sec:.0f}s")
    log("E1 work finished:", sum(not os.path.exists(os.path.join(JOBS, jid(j) + ".npz")) for j in jobs), "left")


def collect():
    import pandas as pd
    rows = []
    for f in glob.glob(os.path.join(JOBS, "*.npz")):
        j = json.load(open(f[:-4] + ".json"))["job"]; z = np.load(f)
        for t in z.files:
            y = np.load(os.path.join(TGT, f"{t}.npz"))["y"]
            rows.append(dict(kind=j["kind"], src=j["dom"], tgt=t, model=j["model"], seed=j["seed"],
                             rmse=float(np.sqrt(np.mean((z[t] - y) ** 2)))))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "e1_rmse_long.csv"), index=False)
    tr = df[df.kind == "tr"].groupby(["src", "tgt", "model"]).rmse.mean().rename("rmse_st").reset_index()
    cv = df[df.kind == "cv"].groupby(["tgt", "model"]).rmse.mean().rename("rmse_tt").reset_index()
    m = tr.merge(cv, on=["tgt", "model"]); m["R"] = np.log(m.rmse_st / m.rmse_tt)
    m["cross"] = m.src.str[:2] != m.tgt.str[:2]; m.round(4).to_csv(os.path.join(RES, "e1_pair_summary.csv"), index=False)
    log("E1 collect:", len(df), "rows;", len(m), "pair cells")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prepare", action="store_true"); ap.add_argument("--plan", action="store_true")
    ap.add_argument("--work", type=int, default=0); ap.add_argument("--collect", action="store_true"); ap.add_argument("--resume_from", default="")
    a = ap.parse_args()
    if a.resume_from:
        for f in glob.glob(os.path.join(a.resume_from, "**", "e1_jobs", "*.npz"), recursive=True):
            if not f.endswith(".tmp.npz") and os.path.exists(f[:-4] + ".json"): shutil.copy2(f, JOBS); shutil.copy2(f[:-4] + ".json", JOBS)
    if a.prepare: prepare()
    if a.plan: plan()
    if a.work: work(a.work)
    if a.collect: collect()
