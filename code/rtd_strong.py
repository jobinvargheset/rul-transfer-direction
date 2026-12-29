"""M4: stronger sequence model, rules in ../STRONG_MODEL_RULES.md. Reuses rtd.py (data, N1) and rtd_main.py (splits).
  --work --shard i/n   run (resumable) jobs i mod n on the visible GPU
  --test               one tiny N-CMAPSS and one C-MAPSS job, 2 epochs, written to results/test
"""
import os, sys, json, time, glob, shutil, argparse
import numpy as np
import torch, torch.nn as nn
import rtd
from rtd import make_norm, build, WIN, CAP, RES, log
from rtd_main import BLOCKS, FAM, split_units, units_of

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [0, 1, 2, 3, 4]
MAX_EPOCHS, PATIENCE = 120, 15
HOURS = float(os.environ.get("RTD_HOURS", "10.5"))
T_START = time.time()


class Block(nn.Module):
    def __init__(s, w, d):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(w, w, 3, padding=d, dilation=d), nn.ReLU(), nn.Dropout(0.1),
                            nn.Conv1d(w, w, 3, padding=d, dilation=d))
    def forward(s, x): return torch.relu(x + s.f(x))


class TCN(nn.Module):
    def __init__(s, c, w):
        super().__init__()
        s.inp = nn.Conv1d(c, w, 1); s.blocks = nn.Sequential(*[Block(w, d) for d in (1, 2, 4, 8, 1)])
        s.out = nn.Linear(w, 1)
    def forward(s, x): return s.out(s.blocks(s.inp(x.transpose(1, 2)))[:, :, -1])


class LSTM2(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.rnn = nn.LSTM(c, 96, num_layers=2, dropout=0.2, batch_first=True); s.out = nn.Linear(96, 1)
    def forward(s, x): return s.out(s.rnn(x)[0][:, -1])


CANDIDATES = {"tcn64": lambda c: TCN(c, 64), "tcn128": lambda c: TCN(c, 128), "lstm96": lambda c: LSTM2(c)}


def tensor(a): return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEV)


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(X[i:i + 4096]).squeeze(1) for i in range(0, len(X), 4096)])


def train(make, tr, va, cap, seed, max_epochs):
    torch.manual_seed(seed); np.random.seed(seed)
    X, y = tensor(tr[0]), tensor(tr[1] / cap); Xv, yv = tensor(va[0]), tensor(va[1] / cap)
    net = make(X.shape[2]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    bs = 64 if len(X) < 5000 else 256
    best, bad, state = float("inf"), 0, None
    for ep in range(max_epochs):
        net.train(); perm = torch.randperm(len(X)).to(DEV)
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]; opt.zero_grad()
            loss = ((net(X[b]).squeeze(1) - y[b]) ** 2).mean(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        v = float(((predict(net, Xv) - yv) ** 2).mean())
        if not np.isfinite(v): v = float("inf")
        if state is None or v < best - 1e-6:
            best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    net.load_state_dict(state)
    return net, best, ep + 1


def fit(tr, va, cap, seed, max_epochs=MAX_EPOCHS):
    trials = {n: train(m, tr, va, cap, seed, max_epochs) for n, m in CANDIDATES.items()}
    name = min(trials, key=lambda n: trials[n][1])
    net = trials[name][0]
    info = dict(chosen=name, val_mse={n: round(t[1], 6) for n, t in trials.items()}, epochs={n: t[2] for n, t in trials.items()})
    return (lambda W: np.clip(predict(net, tensor(W)).cpu().numpy() * cap, 0, cap).astype(np.float32)), info


def jid(j): return f"{j['kind']}_{j['dom']}_M4_N1_s{j['seed']}"


def run_job(j, jobs_dir, max_epochs=MAX_EPOCHS):
    out = os.path.join(jobs_dir, jid(j) + ".npz")
    if os.path.exists(out): return
    t0 = time.time(); d = j["dom"]; fam = FAM[d]; L, cap = WIN[fam], CAP[fam]
    units = units_of(d); keys = sorted(units); res, info = {}, {}
    if j["kind"] == "tr":
        tr_k, va_k = split_units(keys, j["seed"])
        assert not set(tr_k) & set(va_k)
        norm, prep = make_norm("N1", fam, [units[k] for k in tr_k])
        pred, info = fit(build(units, tr_k, norm, L, cap, prep), build(units, va_k, norm, L, cap, prep), cap, j["seed"], max_epochs)
        for t in BLOCKS[fam]:
            if t == d or not os.path.exists(os.path.join(rtd.PREP, f"{t}.npz")): continue
            tu = units_of(t)
            res[f"{t}|N1"] = pred(build(tu, sorted(tu), norm, L, cap, prep)[0])
    else:
        n_all = {k: len(units[k]["y"]) for k in keys}; off = np.cumsum([0] + [n_all[k] for k in keys])
        pos = {k: off[i] for i, k in enumerate(keys)}
        oof = np.full(off[-1], np.nan, np.float32)
        for fi, te_k in enumerate(rtd.unit_folds(keys, 5, 1000 + j["seed"])):
            rest = [x for x in keys if x not in te_k]
            rng = np.random.default_rng(j["seed"] * 31 + fi); r = np.array(rest); rng.shuffle(r)
            nva = max(1, int(round(0.2 * len(r)))); va_k, tr_k = list(r[:nva]), list(r[nva:])
            assert not (set(tr_k) & set(va_k)) and not (set(tr_k) & set(te_k)) and not (set(va_k) & set(te_k))
            norm, prep = make_norm("N1", fam, [units[k] for k in tr_k])
            pred, info[f"fold{fi}"] = fit(build(units, tr_k, norm, L, cap, prep), build(units, va_k, norm, L, cap, prep),
                                          cap, j["seed"], max_epochs)
            for k in sorted(te_k):
                p = pred(build(units, [k], norm, L, cap, prep)[0]); oof[pos[k]:pos[k] + len(p)] = p
        assert not np.isnan(oof).any()
        res[f"{d}|N1"] = oof
    np.savez_compressed(out + ".tmp.npz", **res); os.replace(out + ".tmp.npz", out)
    json.dump(dict(job=j, info=info, seconds=round(time.time() - t0, 1)), open(out[:-4] + ".json", "w"))
    log("done", jid(j), f"{time.time() - t0:.0f}s")


def all_jobs():
    jobs = [dict(kind=k, dom=d, seed=s) for fam in ("ncmapss", "cmapss") for s in SEEDS for d in BLOCKS[fam] for k in ("tr", "cv")]
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", action="store_true"); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--test", action="store_true"); ap.add_argument("--resume_from", default="")
    a = ap.parse_args()
    jobs_dir = os.path.join(RES, "test" if a.test else "jobs_m4"); os.makedirs(jobs_dir, exist_ok=True)
    log("device", DEV, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    if a.resume_from:
        for f in glob.glob(os.path.join(a.resume_from, "**", "jobs_m4", "*_M4_*"), recursive=True):
            if ".tmp." not in f: shutil.copy2(f, jobs_dir)
    if a.test:
        for d in ("DS01", "FD001"):
            run_job(dict(kind="tr", dom=d, seed=0), jobs_dir, max_epochs=2)
        run_job(dict(kind="cv", dom="DS01", seed=0), jobs_dir, max_epochs=2)
    if a.work:
        i, n = map(int, a.shard.split("/"))
        todo = [j for k, j in enumerate(all_jobs()) if (k // 2) % n == i]   # tr and cv of a domain/seed stay balanced
        for j in todo:
            if (time.time() - T_START) / 3600 > HOURS: break
            run_job(j, jobs_dir)
        log("shard", a.shard, "left", sum(not os.path.exists(os.path.join(jobs_dir, jid(j) + ".npz")) for j in todo))
