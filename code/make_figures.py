"""Figures 1-9 and Tables T1-T4 (DESIGN_v1 §11). Static, light mode, journal style.
Usage (from the study folder): RTD_OUT=kaggle_output/main_v2 python code/make_figures.py"""
import os, sys, json, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtd
from rtd import load_units

RES = os.path.join(rtd.OUT, "results"); FIG = os.path.join(os.path.dirname(rtd.OUT.rstrip("/\\")), "..", "figures")
FIG = os.environ.get("RTD_FIGDIR") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")); os.makedirs(FIG, exist_ok=True)
# validated default palette (dataviz reference instance), light mode
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID, MID = "#191919", "#666666", "#e3e3e3", "#efefef"
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", MID, "#f08a8a", "#c42b2c"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "text.color": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
C = ["FD001", "FD002", "FD003", "FD004"]; N = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]; ALL = C + N
BCOL = lambda d: BLUE if d.startswith("FD") else ORANGE
ps = pd.read_csv(os.path.join(RES, "pair_summary.csv")); hp = pd.read_csv(os.path.join(RES, "h2h4_pairs.csv"))
h2 = json.load(open(os.path.join(RES, "h2h4_results.json"))); h1 = json.load(open(os.path.join(RES, "h1_results.json")))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig); print("saved", name)


def Rbar(norm):
    return ps[(ps.norm == norm) & ps.model.isin(["M1", "M2"])].groupby(["src", "tgt"]).R.mean()


def note(fig, x, y, s, **kw):
    """Footnote inside the figure (working copies only); RTD_NOFOOT=1 drops it for the manuscript, where the caption is in the text."""
    if os.environ.get("RTD_NOFOOT") != "1": fig.text(x, y, s, **kw)


def grid(ax): ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def place_labels(ax, items, others, fs=7, color=TXT):
    """Greedy label placement: items = [(text, (x, y))]; others = all marker positions (data coords).
    Tries 8 offsets per label, keeps the one overlapping fewest markers, earlier labels and the axes edge."""
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.asarray(others, float)); ab = ax.get_window_extent(r); boxes = []
    C = [(6, 4, "left"), (6, -11, "left"), (-6, 4, "right"), (-6, -11, "right"), (0, 8, "center"), (0, -16, "center"),
         (10, -3, "left"), (-10, -3, "right")]
    for s, xy in items:
        best = None
        for dx, dy, ha in C:
            a = ax.annotate(s, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=fs, color=color, zorder=5, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
            bb = a.get_window_extent(r).expanded(1.08, 1.15)
            cost = sum(bb.contains(px, py) for px, py in pts) + 3 * sum(bb.overlaps(b) for b in boxes)
            cost += 5 * (bb.x0 < ab.x0 or bb.x1 > ab.x1 or bb.y0 < ab.y0 or bb.y1 > ab.y1)
            if best is None or cost < best[0]:
                if best: best[1].remove()
                best = (cost, a, bb)
            else: a.remove()
        boxes.append(best[2])


# ------------------------------------------------------------------ Fig 1: domains on a circle (MDS order) + easier-direction arrows
def fig1():
    """Domains sit on a circle in the angular order of a 2-D MDS of symmetric feature MMD, so neighbours are similar
    domains but no two markers or labels can overlap. Arrows follow the easier direction (lower R-bar)."""
    from sklearn.manifold import MDS
    R = Rbar("N1"); fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.6))
    for ax, doms, title, k in ((axs[0], C, "C-MAPSS", 6), (axs[1], N, "N-CMAPSS", 14)):
        D = np.zeros((len(doms), len(doms)))
        for i, a in enumerate(doms):
            for j, b in enumerate(doms):
                if i != j: D[i, j] = np.mean([hp[(hp.src == a) & (hp.tgt == b)].D2.iloc[0], hp[(hp.src == b) & (hp.tgt == a)].D2.iloc[0]])
        try: mds = MDS(n_components=2, metric="precomputed", random_state=0, n_init=8, init="random")
        except TypeError: mds = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=8)
        xy = mds.fit_transform(np.sqrt(D)); xy -= xy.mean(0)
        order = np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))
        ang = {doms[o]: np.pi / 2 - 2 * np.pi * r / len(doms) for r, o in enumerate(order)}
        P = {d: np.array([np.cos(a), np.sin(a)]) for d, a in ang.items()}
        pairs = sorted(((abs(R[(a, b)] - R[(b, a)]), a, b) for a, b in itertools.combinations(doms, 2)), reverse=True)[:k]
        amax = max(p[0] for p in pairs)
        for absA, a, b in sorted(pairs):
            s, t = (a, b) if R[(a, b)] < R[(b, a)] else (b, a)          # arrow along the easier direction s -> t
            ax.annotate("", xy=P[t], xytext=P[s], zorder=2, arrowprops=dict(arrowstyle="-|>", color=SEQ(0.35 + 0.65 * absA / amax),
                        lw=0.8 + 2.2 * absA / amax, shrinkA=8, shrinkB=8, mutation_scale=10, connectionstyle="arc3,rad=0.12"))
        for d in doms:
            ax.scatter(*P[d], marker="s", s=48, color=BCOL(d), edgecolor="white", linewidth=1.5, zorder=3)
            u = P[d] / np.linalg.norm(P[d]); ha = "left" if u[0] > 0.3 else "right" if u[0] < -0.3 else "center"
            ax.annotate(d, P[d], xytext=(13 * u[0], 11 * u[1] - 3), textcoords="offset points", ha=ha, fontsize=7.5, color=TXT, zorder=5)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal")
        ax.set_title(f"{title}: {k} most asymmetric pairs", loc="left"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)); cb = fig.colorbar(sm, ax=axs, shrink=0.6, pad=0.05)
    cb.set_label("|A| relative to the largest in panel"); cb.outline.set_visible(False)
    note(fig, 0.01, -0.02, "Order around the circle: angle in a 2-D MDS of symmetric feature MMD (N1 space). Arrow: the easier transfer direction (lower R̄).",
             fontsize=6.5, color=TXT2)
    save(fig, "fig1_domain_map")


# ------------------------------------------------------------------ Fig 2: transfer matrices (R and A), M2, N1
def fig2():
    """v6: one matrix per dataset (no empty cross-dataset blocks); R-bar = mean of LightGBM and CNN, as in the text."""
    Rb = Rbar("N1")
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.7), gridspec_kw={"width_ratios": [4, 9], "wspace": 0.35})
    v = max(abs(Rb.min()), abs(Rb.max()))
    for ax, doms, ttl in ((axs[0], C, "(a) C-MAPSS"), (axs[1], N, "(b) N-CMAPSS")):
        k = len(doms); M = np.full((k, k), np.nan)
        for i, a in enumerate(doms):
            for j, b in enumerate(doms):
                if a != b: M[i, j] = Rb[(a, b)]
        im = ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -v, v))
        for i in range(k):
            ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, color="#ececec", lw=0))
            for j in range(k):
                if i != j: ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5 if k == 4 else 5.2,
                                   color="white" if abs(M[i, j]) > 0.6 * v else TXT)
        ax.set_xticks(range(k)); ax.set_xticklabels(doms, rotation=90); ax.set_yticks(range(k)); ax.set_yticklabels(doms)
        ax.set_xlabel("target t"); ax.set_ylabel("source s"); ax.tick_params(length=0); ax.set_title(ttl, loc="left")
        for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=axs, shrink=0.75, pad=0.02); cb.set_label("R̄ = ln(RMSE$_{s→t}$ / RMSE$_{t→t}$)"); cb.outline.set_visible(False)
    note(fig, 0.01, -0.03, "Mean of LightGBM and CNN, N1, 5 seeds. Grey diagonal: in-domain reference. The asymmetry A is the difference between cells mirrored across the diagonal.",
             fontsize=6.5, color=TXT2)
    save(fig, "fig2_transfer_matrices")


# ------------------------------------------------------------------ Fig 3: 3-D operating envelope and coverage
def fig3():
    from sklearn.neighbors import NearestNeighbors
    fig = plt.figure(figsize=(7.4, 3.6))
    for k, (s, t, scale) in enumerate((("FD001", "FD002", 1.0), ("DS01", "DS03", 1e-3))):
        Us, Ut = load_units(s), load_units(t)
        S = np.vstack([u["W"][:, :3] for u in Us.values()]).astype(float); T = np.vstack([u["W"][:, :3] for u in Ut.values()]).astype(float)
        rng = np.random.default_rng(0); S = S[rng.choice(len(S), min(1500, len(S)), replace=False)]; T = T[rng.choice(len(T), min(1500, len(T)), replace=False)]
        tol = rtd.SETTING_TOL['cmapss' if s.startswith('FD') else 'ncmapss'][:3]; mu, sd = S.mean(0), np.maximum(S.std(0), tol); Sz, Tz = (S - mu) / sd, (T - mu) / sd
        thr = max(np.quantile(NearestNeighbors(n_neighbors=6).fit(Sz).kneighbors(Sz)[0][:, 1:].mean(1), 0.95), float(np.linalg.norm(tol / sd)))
        cov = NearestNeighbors(n_neighbors=5).fit(Sz).kneighbors(Tz)[0].mean(1) <= thr
        ax = fig.add_subplot(1, 2, k + 1, projection="3d"); a = 1.0 if s.startswith("FD") else 1e-3
        ax.scatter(S[:, 0] * a, S[:, 1], S[:, 2], s=4, color=BLUE, alpha=0.35, label=f"source {s}", depthshade=False)
        ax.scatter(T[cov, 0] * a, T[cov, 1], T[cov, 2], s=4, color="#9c9c9c", alpha=0.5, label=f"target {t}, covered", depthshade=False)
        ax.scatter(T[~cov, 0] * a, T[~cov, 1], T[~cov, 2], s=6, color=ORANGE, alpha=0.8, label=f"target {t}, not covered", depthshade=False)
        ax.set_xlabel("altitude (kft)" if s.startswith("FD") else "altitude (kft)"); ax.set_ylabel("Mach"); ax.set_zlabel("TRA")
        ax.set_title(f"({'ab'[k]}) {s} → {t}: coverage D1 = {hp.set_index(['src', 'tgt']).D1[(s, t)]:.2f}", loc="left")
        ax.view_init(elev=20, azim=-60); ax.legend(loc="upper left", fontsize=6, markerscale=2)
        for p in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane): p.set_facecolor("white"); p.set_edgecolor(GRID)
    note(fig, 0.01, -0.02, "FD001 runs at a single operating condition (one point). Settings per cycle (C-MAPSS) or per-flight means (N-CMAPSS). Covered: 5-NN distance within the source's 95th-percentile kNN distance.",
             fontsize=6.5, color=TXT2)
    save(fig, "fig3_operating_envelope")


# ------------------------------------------------------------------ Fig 4: response surface R over (coverage, MMD)
def fig4():
    """v6: 2-D views instead of the 3-D plane."""
    from scipy.stats import spearmanr
    d = hp.copy()
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"wspace": 0.32})
    ax = axs[0]; grid(ax)
    for blk, mk, lab in (("cmapss", "s", "C-MAPSS"), ("ncmapss", "o", "N-CMAPSS")):
        m = d.block == blk
        sc = ax.scatter(d.D2[m], d.R[m], c=d.D1[m], cmap=SEQ, vmin=0, vmax=1, marker=mk, s=22, edgecolor=TXT2, linewidth=0.4, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("feature MMD² D2 (log scale)"); ax.set_ylabel("R̄"); ax.axhline(np.log(2), color=TXT2, ls="--", lw=0.8)
    ax.text(ax.get_xlim()[0] * 1.3, np.log(2) + 0.03, "R̄ = ln 2", fontsize=6.5, color=TXT2)
    cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("coverage D1"); cb.outline.set_visible(False)
    leg = ax.legend(loc="upper left", fontsize=6.5)
    for hd in leg.legend_handles: hd.set_facecolor("white")
    ax.set_title(f"(a) ρ(D2) = {spearmanr(d.D2, d.R)[0]:.2f}", loc="left")
    ax2 = axs[1]; grid(ax2)
    for blk, col, mk in (("cmapss", BLUE, "s"), ("ncmapss", ORANGE, "o")):
        m = d.block == blk; ax2.scatter(d.D6[m], d.R[m], s=18, color=col, marker=mk, edgecolor="white", linewidth=0.5)
    ax2.set_xscale("log"); ax2.set_xlabel("early-life MMD² D6 (first 10 cycles, log scale)"); ax2.set_ylabel("R̄")
    rc = spearmanr(d.D6[d.block == "cmapss"], d.R[d.block == "cmapss"])[0]; rn = spearmanr(d.D6[d.block == "ncmapss"], d.R[d.block == "ncmapss"])[0]
    ax2.set_title(f"(b) ρ(D6): all {spearmanr(d.D6, d.R)[0]:.2f}, C {rc:.2f}, N {rn:.2f}", loc="left")
    note(fig, 0.01, -0.07, "R̄ = mean of LightGBM and CNN, N1; 84 within-dataset pairs.", fontsize=6.5, color=TXT2)
    save(fig, "fig4_explanation")


# ------------------------------------------------------------------ Fig 5: LOTO prediction
def fig5():
    d = hp; fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.35})
    ax = axs[0]; grid(ax)
    for blk, col, lab in (("cmapss", BLUE, "C-MAPSS"), ("ncmapss", ORANGE, "N-CMAPSS")):
        m = d.block == blk; ax.scatter(d.pred_loto_full[m], d.R[m], s=14, color=col, edgecolor="white", linewidth=0.5, label=lab)
    lim = [min(d.pred_loto_full.min(), d.R.min()) - .05, max(d.pred_loto_full.max(), d.R.max()) + .05]
    ax.plot(lim, lim, color=TXT2, lw=0.8, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlim(lim); ax.set_ylim(lim)
    worst = d.assign(err=(d.R - d.pred_loto_full).abs()).nlargest(4, "err")
    ax.scatter(worst.pred_loto_full, worst.R, s=45, facecolor="none", edgecolor=TXT, linewidth=0.8)
    ax.text(0.97, 0.03, "four largest errors (circled):\n" + "\n".join(f"{r.src}→{r.tgt}" for r in worst.itertuples()),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=TXT2)
    ax.set_xlabel("LOTO-predicted R̄ (pre-specified model)"); ax.set_ylabel("observed R̄"); ax.legend(loc="upper left")
    ax.set_title(f"(a) held-out targets, ρ = {h2['H2_LOTO_rho']['full']:.2f}", loc="left")
    ax = axs[1]; grid(ax); names = ["full", "mmd", "null"]; lab = ["D1+D2+D3+D4", "MMD only", "block only"]; w = 0.36; xs = np.arange(3)
    ax.bar(xs - w / 2 - 0.01, [h2["H2_LOTO_rho"][n] for n in names], w, color=BLUE, label="leave one target out")
    ax.bar(xs + w / 2 + 0.01, [h2["H2_LOSO_rho"][n] for n in names], w, color=AQUA, label="leave one source out")
    for i, n in enumerate(names):
        for off, key in ((-w / 2 - .01, "H2_LOTO_rho"), (w / 2 + .01, "H2_LOSO_rho")):
            v = h2[key][n]; ax.text(i + off, v + 0.015 if v >= 0 else 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=TXT)
    ax.axhline(0, color=TXT2, lw=0.8); ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=7); ax.set_ylabel("Spearman ρ (predicted vs observed)")
    ax.legend(loc="lower left"); ax.set_title("(b) shift-measure models", loc="left")
    save(fig, "fig5_prediction")


# ------------------------------------------------------------------ Fig 6: direction vs coverage difference
def fig6():
    R = Rbar("N1"); D1 = {(r.src, r.tgt): r.D1 for r in hp.itertuples()}; rows = []
    for a, b in itertools.combinations(ALL, 2):
        if (a, b) in R.index and (b, a) in R.index: rows.append((a, b, R[(a, b)] - R[(b, a)], D1[(a, b)] - D1[(b, a)]))
    fig, ax = plt.subplots(figsize=(4.6, 3.6)); grid(ax)
    xm = max(abs(r[3]) for r in rows) * 1.1; ym = max(abs(r[2]) for r in rows) * 1.1
    ax.fill_between([0, xm], -ym, 0, color="#eaf3fd", zorder=0); ax.fill_between([-xm, 0], 0, ym, color="#eaf3fd", zorder=0)
    ax.axhline(0, color=TXT2, lw=0.8); ax.axvline(0, color=TXT2, lw=0.8)
    for a, b, A, dD in rows:
        c = a.startswith("FD"); ax.scatter(dD, A, marker="s" if c else "o", s=26 if c else 14, color=BCOL(a), edgecolor="white", linewidth=0.6, zorder=3)
    lab = {("FD001", "FD003"): (0.03, 0.68), ("DS01", "DS03"): (0.03, -0.62), ("FD001", "FD002"): (-0.40, 0.70)}
    txt = {("FD001", "FD002"): "FD001↔FD002 and\nFD003↔FD004"}
    for a, b, A, dD in rows:
        if (a, b) in lab:
            ax.annotate(txt.get((a, b), f"{a}↔{b}"), (dD, A), xytext=lab[(a, b)], textcoords="data", fontsize=6.5, color=TXT,
                        arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.6, shrinkB=4),
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.9))
    ax.set_xlim(-xm, xm); ax.set_ylim(-ym, ym)
    ax.set_xlabel("ΔD1 = coverage(s→t) − coverage(t→s)"); ax.set_ylabel("Ā(s,t) = R̄(s→t) − R̄(t→s)")
    ax.scatter([], [], marker="s", color=BLUE, label="C-MAPSS pair"); ax.scatter([], [], marker="o", color=ORANGE, label="N-CMAPSS pair")
    ax.legend(loc="upper right")
    ag = h2["H3a"]; ax.set_title(f"Direction follows coverage in {ag['agree']}/{ag['n']} pairs (shaded)", loc="left")
    note(fig, 0.01, -0.03, "Shaded quadrants: higher coverage in one direction and lower gap in that direction. Holm-adjusted p = "
             f"{json.load(open(os.path.join(RES, 'h2h4_results.json')))['holm']['H3a']['p_holm']:.2f}.", fontsize=6.5, color=TXT2)
    save(fig, "fig6_direction_vs_coverage")


# ------------------------------------------------------------------ Fig 7: normalisation slope chart
def fig7():
    Rs = {n: Rbar(n) for n in ("N1", "N2", "N3")}; fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.2), sharey=True)
    for ax, doms, col, title in ((axs[0], C, BLUE, "C-MAPSS (6 pairs)"), (axs[1], N, ORANGE, "N-CMAPSS (36 pairs)")):
        grid(ax); vals = []
        for a, b in itertools.combinations(doms, 2):
            v = [abs(Rs[n][(a, b)] - Rs[n][(b, a)]) for n in ("N1", "N2", "N3")]; vals.append(v)
            ax.plot([0, 1, 2], v, color=col, alpha=0.35, lw=0.9, marker="o", ms=2.5)
        med = np.median(vals, axis=0); ax.plot([0, 1, 2], med, color=TXT, lw=2.2, marker="s", ms=5, label="median")
        for i, m in enumerate(med): ax.text(i + 0.06, m, f"{m:.2f}", fontsize=7, color=TXT, va="center")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["N1\nglobal min–max", "N2\ncondition-wise", "N3\ntarget-batch"]); ax.set_title(title, loc="left")
        ax.set_xlim(-0.2, 2.4)
    axs[0].set_ylabel("|Ā| (mean of LightGBM and CNN)"); axs[0].legend(loc="upper left")
    h4 = h2["H4"]; note(fig, 0.01, -0.06, f"H4 (N1 vs N2, 42 pairs): median |Ā| {h4['median_absA_N1']:.2f} → {h4['median_absA_N2']:.2f}; Wilcoxon p = {h4['p_two_sided']:.3f} "
                            f"(Holm {h2['holm']['H4']['p_holm']:.3f}). N3 uses target statistics (transductive reference).", fontsize=6.5, color=TXT2)
    save(fig, "fig7_normalisation")


# ------------------------------------------------------------------ Fig 8: engine-level example (good vs bad direction)
def fig8():
    J = os.path.join(RES, "jobs"); T = os.path.join(RES, "targets")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (s, t) in zip(axs, (("FD003", "FD001"), ("FD001", "FD003"))):
        tg = np.load(os.path.join(T, f"{t}.npz")); uid = tg["uid"]; yall = np.minimum(tg["y"], 125)
        Pall = np.vstack([np.load(os.path.join(J, f"tr_{s}_M1_N1_s{k}.npz"))[f"{t}|N1"] for k in range(5)])
        Qall = np.vstack([np.load(os.path.join(J, f"cv_{t}_M1_N1_s{k}.npz"))[f"{t}|N1"] for k in range(5)])
        e = pd.Series({v: np.sqrt(np.mean((Pall.mean(0)[uid == v] - yall[uid == v]) ** 2)) for v in np.unique(uid)})
        u = (e - e.median()).abs().idxmin(); m = uid == u
        y = yall[m]; x = np.arange(m.sum()); P = Pall[:, m]; Q = Qall[:, m]
        grid(ax); ax.plot(x, y, color=TXT, lw=1.6, label="true RUL (capped 125)")
        ax.fill_between(x, Q.min(0), Q.max(0), color=AQUA, alpha=0.2, lw=0); ax.plot(x, Q.mean(0), color=AQUA, lw=1.4, label=f"in-domain ({t}, 5-fold CV)")
        ax.fill_between(x, P.min(0), P.max(0), color=BLUE, alpha=0.2, lw=0); ax.plot(x, P.mean(0), color=BLUE, lw=1.6, label=f"zero-shot from {s}")
        rm = np.sqrt(np.mean((P.mean(0) - y) ** 2)); ax.set_title(f"({'ab'[(s, t) == ('FD001', 'FD003')]}) {s} → {t}, engine {u[1:]}: RMSE {rm:.1f}", loc="left")
        ax.set_xlabel("cycle"); ax.legend(loc="lower left", fontsize=6.5)
    axs[0].set_ylabel("RUL (cycles)")
    note(fig, 0.01, -0.07, "LightGBM, N1. Line: mean of 5 seeds; band: seed range. Each panel shows the target engine with the median zero-shot RMSE for that direction.",
             fontsize=6.5, color=TXT2)
    save(fig, "fig8_engine_example")


# ------------------------------------------------------------------ Fig 9: risk flag ROC and decision curve
def fig9():
    """v6: ROC per dataset as well as pooled; decision curve over the pre-set thresholds 0.1-0.5 only."""
    from sklearn.metrics import roc_curve, roc_auc_score
    y = (hp.R > np.log(2)).astype(int).values; p = hp.risk_prob.values
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0)); ax = axs[0]; grid(ax)
    for m, col, lab, ls in ((np.ones(len(y), bool), TXT, "all 84", "-"), ((hp.block == "cmapss").values, BLUE, "C-MAPSS", "-"), ((hp.block == "ncmapss").values, ORANGE, "N-CMAPSS", "-")):
        fpr, tpr, _ = roc_curve(y[m], p[m]); ax.plot(fpr, tpr, color=col, lw=1.8, ls=ls, drawstyle="steps-post", label=f"{lab}: {roc_auc_score(y[m], p[m]):.2f}")
    ax.plot([0, 1], [0, 1], color=TXT2, ls="--", lw=0.8)
    ax.set_xlabel("false-alarm rate"); ax.set_ylabel("detection rate"); ax.set_title("(a) LOTO ROC (AUROC)", loc="left"); ax.legend(loc="lower right", fontsize=6.5)
    ax = axs[1]; grid(ax); th = np.linspace(0.1, 0.5, 41); n = len(y)
    nb = [(np.sum((p >= t) & (y == 1)) - np.sum((p >= t) & (y == 0)) * t / (1 - t)) / n for t in th]
    nb_all = [(y.sum() - (n - y.sum()) * t / (1 - t)) / n for t in th]
    ax.plot(th, nb, color=BLUE, lw=2, label="risk flag (D1–D4)"); ax.plot(th, nb_all, color=ORANGE, lw=1.4, label="flag every pair")
    ax.axhline(0, color=TXT2, lw=1.0, label="flag none"); ax.set_ylim(-0.15, max(nb) + 0.05); ax.set_xlim(0.1, 0.5)
    ax.set_xlabel("risk threshold"); ax.set_ylabel("net benefit"); ax.legend(loc="upper right"); ax.set_title("(b) decision curve, all 84 pairs", loc="left")
    note(fig, 0.01, -0.07, f"Risky pair: R̄ > ln 2; {y.sum()} of {n} pairs. Logistic regression, leave one target out.", fontsize=6.5, color=TXT2)
    save(fig, "fig9_risk_flag")


# ------------------------------------------------------------------ Tables
def tables():
    from analysis_h2h4 import FAULTS
    man = json.load(open(os.path.join(RES, "data_manifest.json"))); cv = ps.drop_duplicates(["tgt", "model", "norm"])
    rows = []
    for d in ALL:
        mi = man[d]; n_units = mi.get("n_units") or (mi["n_dev"] + mi["n_test"])
        ref = {m: cv[(cv.tgt == d) & (cv.model == m) & (cv.norm == "N1")].rmse_tt.iloc[0] for m in ("M0", "M1", "M2", "M3")}
        rows.append(dict(domain=d, units=n_units, life=f"{mi['life_range'][0]}–{mi['life_range'][1]}",
                         conditions=(1 if d in ("FD001", "FD003") else 6) if d.startswith("FD") else "flight classes " + ",".join(map(str, mi["flight_classes"])),
                         fault_components="+".join(sorted(FAULTS[d])), **{f"RMSE_tt_{m}": round(v, 2) for m, v in ref.items()}))
    t1 = pd.DataFrame(rows)
    hol = h2["holm"]; t3 = pd.DataFrame([dict(test=k, p=v["p"], p_holm=v["p_holm"]) for k, v in hol.items()])
    t4 = pd.DataFrame([dict(validation=v, model=m, rho=h2[f"H2_{v}_rho"][m]) for v in ("LOTO", "LOSO") for m in ("full", "mmd", "null")])
    with open(os.path.join(FIG, "tables.md"), "w", encoding="utf-8") as f:
        f.write("# Tables (generated by code/make_figures.py)\n\n## T1 Domains, metadata and in-domain references (RMSE_tt, N1, mean of 5 seeds)\n\n")
        f.write(t1.to_markdown(index=False) + "\n\nUnits: all units used (N-CMAPSS dev + test). Life in cycles (C-MAPSS) or flights (N-CMAPSS).\n\n")
        f.write("## T3 Primary tests (Holm across five)\n\n" + t3.to_markdown(index=False) + "\n\n")
        f.write("## T4 Leave-one-out prediction of R̄ (Spearman ρ)\n\n" + t4.to_markdown(index=False) + "\n\n")
        f.write("T2 (comparison with published in-domain values) and T5 (practitioner checklist) are written during drafting.\n")
    print("saved tables.md")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, tables): f()
