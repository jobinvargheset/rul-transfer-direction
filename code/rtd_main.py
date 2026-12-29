"""RUL transfer direction: main runs (DESIGN_v1 + DEV-1). Uses rtd.py (prepare, normalisation, models).

Jobs (resumable, one .npz per job in results/jobs/):
  tr|<src>|<model>|<norm>|<seed>  train on the source (unit split 80/20, seeded), predict ALL units of every
                                  in-block target (and the source itself is not a target). N1 jobs also give N3.
  cv|<dom>|<model>|<norm>|<seed>  in-domain unit-grouped 5-fold CV on the domain -> out-of-fold predictions for
                                  every unit (the RMSE_tt reference on the same units as the transfer predictions)
Models M0 (constant), M1 LightGBM, M2 CNN, M3 LSTM; norms N1, N2 (source-only), N3 (transductive, evaluation only).
Order: cheap first (N-CMAPSS, then C-MAPSS M0/M1, M2, M3). Workers stop taking new jobs after RTD_HOURS (10.5).

Modes: --plan (job list), --work (run jobs with a process pool), --collect (pair-level summary for monitoring).
"""
import os, sys, json, glob, time, argparse, shutil
import numpy as np
import rtd
from rtd import load_units, make_norm, build, fit, WIN, CAP, RES, log

BLOCKS = {"cmapss": ["FD001", "FD002", "FD003", "FD004"],
          "ncmapss": ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]}
FAM = {d: f for f, ds in BLOCKS.items() for d in ds}
MODELS = ["M0", "M1", "M2", "M3"]
NORMS = ["N1", "N2"]
SEEDS = [0, 1, 2, 3, 4]
if os.environ.get("RTD_SUBSET"):   # subset runs (smoke test, cap-130 sensitivity): "FD001,FD003;M1,M2;N1;0,1"
    _d, _m, _n, _s = os.environ["RTD_SUBSET"].split(";")
    BLOCKS = {f: [d for d in ds if d in _d.split(",")] for f, ds in BLOCKS.items()}
    MODELS = _m.split(","); NORMS = _n.split(","); SEEDS = [int(x) for x in _s.split(",")]
JOBS = os.path.join(RES, "jobs"); TGT = os.path.join(RES, "targets")
os.makedirs(JOBS, exist_ok=True); os.makedirs(TGT, exist_ok=True)
HOURS = float(os.environ.get("RTD_HOURS", "10.5"))
T_START = float(os.environ.get("RTD_T0", time.time()))


def domains():
    return [d for d in BLOCKS["ncmapss"] + BLOCKS["cmapss"] if os.path.exists(os.path.join(rtd.PREP, f"{d}.npz"))]


def plan():
    avail = domains(); jobs = []
    cost = {("ncmapss", m): 0 for m in MODELS}
    cost.update({("cmapss", "M0"): 1, ("cmapss", "M1"): 1, ("cmapss", "M2"): 2, ("cmapss", "M3"): 3})
    for fam in ("ncmapss", "cmapss"):
        for m in MODELS:
            for d in [x for x in BLOCKS[fam] if x in avail]:
                for n in NORMS:
                    for s in SEEDS:
                        jobs.append(dict(kind="tr", dom=d, model=m, norm=n, seed=s, fam=fam, cost=cost[(fam, m)]))
                        jobs.append(dict(kind="cv", dom=d, model=m, norm=n, seed=s, fam=fam, cost=cost[(fam, m)]))
    jobs.sort(key=lambda j: (j["cost"], j["fam"] != "ncmapss"))
    json.dump(jobs, open(os.path.join(RES, "jobs.json"), "w"))
    # targets: windows' true RUL, unit id and cycle, once per domain (same for every norm and model)
    for d in avail:
        units = load_units(d); keys = sorted(units)
        L = WIN[FAM[d]]
        y = np.concatenate([units[k]["y"] for k in keys]); uid = np.concatenate([[k] * len(units[k]["y"]) for k in keys])
        cyc = np.concatenate([units[k]["cycle"] for k in keys])
        np.savez_compressed(os.path.join(TGT, f"{d}.npz"), y=y.astype(np.float32), uid=uid.astype("U8"), cycle=cyc)
    log("planned", len(jobs), "jobs over", len(avail), "domains:", avail)
    return jobs


def jid(j):
    return f"{j['kind']}_{j['dom']}_{j['model']}_{j['norm']}_s{j['seed']}"


_U = {}
def units_of(d):
    if d not in _U: _U[d] = load_units(d)
    return _U[d]


def split_units(keys, seed, frac=0.2):
    rng = np.random.default_rng(10_000 + seed); r = np.array(sorted(keys)); rng.shuffle(r)
    nva = max(1, int(round(frac * len(r)))); return list(r[nva:]), list(r[:nva])


def run_job(j):
    out = os.path.join(JOBS, jid(j) + ".npz")
    if os.path.exists(out): return jid(j), "skip", 0.0
    if (time.time() - T_START) / 3600 > HOURS: return jid(j), "time", 0.0
    t0 = time.time(); fam, d = j["fam"], j["dom"]; L, cap = WIN[fam], CAP[fam]
    units = units_of(d); keys = sorted(units); res = {}; info = {}
    if j["kind"] == "tr":
        tr_k, va_k = split_units(keys, j["seed"])
        assert not set(tr_k) & set(va_k)                                            # S2
        norm, prep = make_norm(j["norm"], fam, [units[k] for k in tr_k])           # S2: source training units only
        trw = build(units, tr_k, norm, L, cap, prep); vaw = build(units, va_k, norm, L, cap, prep)
        pred, info = fit(j["model"], trw, vaw, cap, j["seed"])
        for t in BLOCKS[fam]:
            if t == d or not os.path.exists(os.path.join(rtd.PREP, f"{t}.npz")): continue
            tu = units_of(t); tk = sorted(tu)
            W = build(tu, tk, norm, L, cap, prep)[0]                                 # target features only, no labels
            res[f"{t}|{j['norm']}"] = pred(W)
            if j["norm"] == "N1":                                                    # N3: transductive target scaling
                n3, p3 = make_norm("N1", fam, [tu[k] for k in tk])
                n3.dead = norm.dead   # DEV-3: the model never saw these channels
                res[f"{t}|N3"] = pred(build(tu, tk, n3, L, cap, p3)[0])
            del W
    else:
        n_all = {k: len(units[k]["y"]) for k in keys}; off = np.cumsum([0] + [n_all[k] for k in keys])
        pos = {k: off[i] for i, k in enumerate(keys)}
        oof = np.full(off[-1], np.nan, np.float32)
        for fi, te_k in enumerate(rtd.unit_folds(keys, 5, 1000 + j["seed"])):
            rest = [x for x in keys if x not in te_k]
            rng = np.random.default_rng(j["seed"] * 31 + fi); r = np.array(rest); rng.shuffle(r)
            nva = max(1, int(round(0.2 * len(r)))); va_k, tr_k = list(r[:nva]), list(r[nva:])
            assert not (set(tr_k) & set(va_k)) and not (set(tr_k) & set(te_k)) and not (set(va_k) & set(te_k))  # S2
            norm, prep = make_norm(j["norm"], fam, [units[k] for k in tr_k])
            pred, inf = fit(j["model"], build(units, tr_k, norm, L, cap, prep), build(units, va_k, norm, L, cap, prep),
                            cap, j["seed"])
            info[f"fold{fi}"] = inf
            for k in sorted(te_k):
                p = pred(build(units, [k], norm, L, cap, prep)[0]); oof[pos[k]:pos[k] + len(p)] = p
        assert not np.isnan(oof).any()
        res[f"{d}|{j['norm']}"] = oof
    np.savez_compressed(out + ".tmp.npz", **res)
    os.replace(out + ".tmp.npz", out)
    json.dump(dict(job=j, info=info, seconds=round(time.time() - t0, 2)), open(out[:-4] + ".json", "w"))
    return jid(j), "done", time.time() - t0


def _init():
    os.environ["RTD_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"


def work(nproc):
    from concurrent.futures import ProcessPoolExecutor
    jobs = json.load(open(os.path.join(RES, "jobs.json")))
    todo = [j for j in jobs if not os.path.exists(os.path.join(JOBS, jid(j) + ".npz"))]
    log(f"work: {len(todo)} of {len(jobs)} jobs to do, {nproc} processes")
    done = 0
    with ProcessPoolExecutor(nproc, initializer=_init) as ex:
        for name, status, sec in ex.map(run_job, todo, chunksize=1):
            if status == "done":
                done += 1
                if done % 25 == 0 or sec > 300: log(f"{done} done; last {name} {sec:.0f}s")
    left = sum(not os.path.exists(os.path.join(JOBS, jid(j) + ".npz")) for j in jobs)
    log(f"work finished: {left} jobs left")
    return left


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))


def collect():
    """Monitoring summary only (the planned analysis is separate): mean RMSE over seeds per pair, and R."""
    import pandas as pd
    rows = []
    for f in glob.glob(os.path.join(JOBS, "*.npz")):
        meta = json.load(open(f[:-4] + ".json"))["job"]; z = np.load(f)
        for key in z.files:
            t, n = key.split("|"); tg = np.load(os.path.join(TGT, f"{t}.npz"))
            y = np.minimum(tg["y"], CAP[FAM[t]])
            rows.append(dict(kind=meta["kind"], src=meta["dom"], tgt=t, model=meta["model"], norm=n, seed=meta["seed"],
                             rmse=rmse(z[key], y)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "rmse_long.csv"), index=False)
    if df.empty: return
    tr = df[df.kind == "tr"].groupby(["src", "tgt", "model", "norm"]).rmse.mean().rename("rmse_st").reset_index()
    cv = df[df.kind == "cv"].groupby(["tgt", "model", "norm"]).rmse.mean().rename("rmse_tt").reset_index()
    cv3 = cv[cv.norm == "N1"].assign(norm="N3")
    m = tr.merge(pd.concat([cv, cv3]), on=["tgt", "model", "norm"], how="left")
    m["R"] = np.log(m.rmse_st / m.rmse_tt)
    m.round(4).to_csv(os.path.join(RES, "pair_summary.csv"), index=False)
    log("collect:", len(df), "rows;", len(m), "pair cells; R not NaN:", int(m.R.notna().sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true"); ap.add_argument("--work", type=int, default=0)
    ap.add_argument("--collect", action="store_true"); ap.add_argument("--resume_from", default="")
    a = ap.parse_args()
    if a.resume_from:     # copy finished jobs from an attached earlier output
        n = 0
        for f in glob.glob(os.path.join(a.resume_from, "**", "jobs", "*.np[z]"), recursive=True):
            if not f.endswith(".tmp.npz") and os.path.exists(f[:-4] + ".json"):
                shutil.copy2(f, JOBS); shutil.copy2(f[:-4] + ".json", JOBS); n += 1
        log("resume: copied", n, "finished jobs")
    if a.plan: plan()
    if a.work: work(a.work)
    if a.collect: collect()
