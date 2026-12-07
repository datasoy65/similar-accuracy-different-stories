"""Aggregation, statistics and figures. Every number is computed from the outputs in
out3/, out_tuned3/, out_check/, out_seedctrl/, out_split3_1/ and out_split3_2/; the results
are written to results4/ (results.json and CSV tables) and the figures to figs4/.
Run from the repository root: python code/agg4.py
Data labels: axis "yontem" = method, "tohum" = seed; *_ozet.csv = summary."""
import glob, itertools, json, os
from math import comb
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import aciklama_kararsizligi_pipeline_v3 as P

os.makedirs("results4", exist_ok=True); os.makedirs("figs4", exist_ok=True)
rng = np.random.default_rng(12345)
CASE = ["german_credit", "adult", "compas", "cc18_37"]
MODELS = ["lr", "rf", "xgb", "mlp"]; METHODS = ["shap", "lime", "perm"]
MNAME = dict(lr="Logistic regression", rf="Random forest", xgb="XGBoost", mlp="Multilayer perceptron")
ENAME = dict(shap="Shapley", lime="Local surrogate", perm="Permutation")
COL = dict(shap="#2a78d6", lime="#eb6834", perm="#1baf7a")
R = {}  # every number reported in the article


def boot_ci(x, B=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return [np.nan, np.nan]
    m = rng.choice(x, (B, len(x))).mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_ci_median(x, B=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = np.median(rng.choice(x, (B, len(x))), axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else np.nan,
                median=float(np.median(x)), ci=boot_ci(x))


def E0(d, k):
    return sum(comb(k, i) * comb(d - k, k - i) / comb(d, k) * i / (2 * k - i)
               for i in range(max(0, 2 * k - d), k + 1))


# ------------------------------------------------------------------ load
names = sorted(os.path.basename(f)[:-9] for f in glob.glob("out3/*_desc.csv"))
desc = pd.concat([pd.read_csv(f"out3/{n}_desc.csv") for n in names]).set_index("dataset")
perf = pd.concat([pd.read_csv(f"out3/{n}_perf.csv") for n in names])
ozet = pd.concat([pd.read_csv(f"out3/{n}_ozet.csv") for n in names]).set_index("dataset")
pairs = pd.concat([pd.read_csv(f"out3/{n}.csv") for n in names if os.path.getsize(f"out3/{n}.csv") > 1])
cons = pd.concat([pd.read_csv(f"out3/{n}_cons.csv") for n in names])
phi = {n: pd.read_csv(f"out3/{n}_phi.csv") for n in names}
folds = {n: pd.read_csv(f"out3/{n}_folds.csv") for n in names}
cc18 = [n for n in names if n.startswith("cc18_") or n == "german_credit"]
R["n_cc18"] = len(cc18); R["cc18_datasets"] = {n: int(desc.loc[n, "did"]) for n in cc18}
R["desc_cc18"] = {c: summ(desc.loc[cc18, c]) for c in ["n", "d", "n_classes", "imbalance", "mean_abs_spearman"]}
R["runtime_hours_total"] = float(desc["seconds"].sum() / 3600)
R["desc_cc18_range"] = {c: [float(desc.loc[cc18, c].min()), float(desc.loc[cc18, c].max())] for c in ["n", "d", "n_classes"]}

# difference between the simulated chance level and the exact formula
dev = []
for n in names:
    d = int(desc.loc[n, "d"])
    for k in P.K_LIST:
        kk = min(k, d // 2)
        dev.append(abs(P.jaccard_null(d, kk) - E0(d, kk)))
R["max_abs_null_sim_minus_exact"] = float(max(dev))

# ------------------------------------------------------------ performance (table)
pc = perf[perf.dataset.isin(cc18)]
R["perf"] = {m: dict(ba_mean=float(pc[pc.model == m].ba_mean.mean()),
                     ba_sd=float(pc[pc.model == m].ba_mean.std(ddof=1)),
                     n_in_set=int(pc[pc.model == m].in_set.sum()),
                     n_best=int(pc[pc.model == m].best.sum())) for m in MODELS}
setsize = pc.groupby("dataset").in_set.sum()
R["setsize_counts"] = {int(k): int(v) for k, v in setsize.value_counts().sort_index().items()}
R["n_set_ge2"] = int((setsize >= 2).sum())
R["eps"] = summ(pc.groupby("dataset").eps.first())
R["n_eps_above_floor"] = int((pc.groupby("dataset").eps.first() > 0.01 + 1e-12).sum())
R["perf_case"] = {n: {m: dict(ba=float(perf[(perf.dataset == n) & (perf.model == m)].ba_mean.iloc[0]),
                              in_set=bool(perf[(perf.dataset == n) & (perf.model == m)].in_set.iloc[0]))
                      for m in MODELS} for n in CASE if n in names}

# ------------------------------------------------- means per axis
pp = pairs[pairs.dataset.isin(cc18)].copy()
AX = {"model": "model", "yontem": "method", "tohum": "seed"}
dax = pp.groupby(["dataset", "axis"])[["tau_b", "J3_adj", "J5_adj", "J10_adj"]].mean().reset_index()
R["axis"] = {}
for a in ["model", "yontem", "tohum"]:
    s = dax[dax.axis == a]
    R["axis"][AX[a]] = {m: summ(s[m]) for m in ["tau_b", "J3_adj", "J5_adj", "J10_adj"]}


def pairlab(r):
    a, b = eval(r.a), eval(r.b)
    if r.axis == "model": return "-".join(sorted([a[0], b[0]], key=MODELS.index))
    if r.axis == "yontem": return "-".join(sorted([a[1], b[1]], key=METHODS.index))
    return a[0] + ":" + a[1]


pp["pair"] = pp.apply(pairlab, axis=1)
dpair = pp.groupby(["dataset", "axis", "pair"])[["tau_b", "J5_adj"]].mean().reset_index()
R["pairs"] = {f"{a}|{p}": {m: summ(g[m]) for m in ["tau_b", "J5_adj"]}
              for (a, p), g in dpair.groupby(["axis", "pair"]) if a != "tohum"}

# ------------------------------------------------------------------- tests
tests = {}
w = dax.pivot(index="dataset", columns="axis", values="J5_adj")
both = w.dropna(subset=["model", "tohum"])
diff = both["model"] - both["tohum"]
tests["H1_J5adj_model_vs_seed"] = dict(n=len(both), p=float(wilcoxon(both["model"], both["tohum"]).pvalue),
                                       median_diff=float(diff.median()), ci=boot_ci_median(diff))
wt = dax.pivot(index="dataset", columns="axis", values="tau_b").dropna(subset=["model", "tohum"])
R["H1_tau_model_minus_seed_median"] = float((wt["model"] - wt["tohum"]).median())
all3 = w.dropna()
R["friedman_J5adj"] = dict(n=len(all3), p=float(friedmanchisquare(all3["model"], all3["yontem"], all3["tohum"]).pvalue)) if len(all3) >= 3 else None
w2 = w.dropna(subset=["yontem", "tohum"]); d2 = w2["yontem"] - w2["tohum"]
R["method_vs_seed_J5adj"] = dict(n=len(w2), p=float(wilcoxon(w2["yontem"], w2["tohum"]).pvalue),
                                 median_diff=float(d2.median()), ci=boot_ci_median(d2))

# H2: seed-axis tau_b per method (models in the near-equivalent set)
seedp = pp[pp.axis == "tohum"].copy(); seedp["method"] = seedp.pair.str.split(":").str[1]
sm = seedp.groupby(["dataset", "method"]).tau_b.mean().unstack()
R["seed_tau_by_method"] = {e: summ(sm[e]) for e in METHODS}
for o in ["shap", "perm"]:
    x = sm.dropna(subset=["lime", o]); dd = x["lime"] - x[o]
    tests[f"H2_seedtau_lime_vs_{o}"] = dict(n=len(x), p=float(wilcoxon(x["lime"], x[o]).pvalue),
                                            median_diff=float(dd.median()), ci=boot_ci_median(dd))

# H3: mixed-effects model (dataset x axis means, random intercept per dataset)
md = dax.merge(desc[["n", "d", "imbalance", "mean_abs_spearman"]], left_on="dataset", right_index=True)
md["inst"] = 1 - md["tau_b"]
for c, f in [("logd", np.log(md.d)), ("corr", md.mean_abs_spearman), ("logimb", np.log(md.imbalance)), ("logn", np.log(md.n))]:
    md[c] = (f - f.mean()) / f.std(ddof=0)
md["axis"] = pd.Categorical(md.axis.map(AX), ["seed", "method", "model"])
FORM = os.environ.get("MIXFORM", "inst ~ C(axis) + logd + corr + logimb + logn")
fit = smf.mixedlm(FORM, md, groups=md["dataset"]).fit(reml=True)
ci = fit.conf_int()
R["mixed"] = {k: dict(coef=float(fit.params[k]), lo=float(ci.loc[k, 0]), hi=float(ci.loc[k, 1]),
                      p=float(fit.pvalues[k])) for k in fit.params.index if k != "Group Var"}
R["mixed_group_var"] = float(fit.cov_re.iloc[0, 0]); R["mixed_resid_var"] = float(fit.scale)
R["mixed_n_obs"] = int(len(md)); R["mixed_n_groups"] = int(md.dataset.nunique())
R["mixed_icc"] = R["mixed_group_var"] / (R["mixed_group_var"] + R["mixed_resid_var"])
for t in ("logd", "corr"):
    if t in R["mixed"]:
        tests[f"H3_{t}"] = dict(p=R["mixed"][t]["p"], coef=R["mixed"][t]["coef"])

# ------------------------------------------------------------- consensus (H4)
cc = cons[cons.dataset.isin(cc18)].copy()
rows = []
for n, g in cc.groupby("dataset"):
    s = g[g.ranking.str.startswith("single")]; lam = g.selected_lambda.iloc[0]
    sel = g[g.ranking == f"consensus:{lam}"].iloc[0]; c0 = g[g.ranking == "consensus:0.0"].iloc[0]
    b = g[g.ranking == "borda"].iloc[0]
    rows.append(dict(dataset=n, lam=lam,
                     single_tau=s.halfsplit_tau.mean(), single_J5=s.halfsplit_J5adj.mean(), single_del=s.deletion_auc.mean(),
                     best_single_del=s.deletion_auc.max(),
                     borda_tau=b.halfsplit_tau, borda_J5=b.halfsplit_J5adj, borda_del=b.deletion_auc,
                     c0_tau=c0.halfsplit_tau, c0_J5=c0.halfsplit_J5adj, c0_del=c0.deletion_auc,
                     sel_tau=sel.halfsplit_tau, sel_J5=sel.halfsplit_J5adj, sel_del=sel.deletion_auc))
cd = pd.DataFrame(rows)
R["cons"] = {c: summ(cd[c]) for c in cd.columns if c not in ("dataset",)}
R["lambda_counts"] = {str(k): int(v) for k, v in cd.lam.value_counts().sort_index().items()}
cd["rel_loss_sel"] = (cd.best_single_del - cd.sel_del) / cd.best_single_del
cd["rel_loss_c0"] = (cd.best_single_del - cd.c0_del) / cd.best_single_del
R["H4_pass_sel"] = int((cd.rel_loss_sel <= 0.05).sum()); R["H4_pass_c0"] = int((cd.rel_loss_c0 <= 0.05).sum())
R["H4_n"] = len(cd); R["rel_loss_sel"] = summ(cd.rel_loss_sel); R["rel_loss_c0"] = summ(cd.rel_loss_c0)
R["n_best_single_del_nonpos"] = int((cd.best_single_del <= 0).sum())
dd = cd.c0_tau - cd.single_tau
tests["H4_c0tau_vs_single"] = dict(n=len(cd), p=float(wilcoxon(cd.c0_tau, cd.single_tau).pvalue),
                                   median_diff=float(dd.median()), ci=boot_ci_median(dd))
dd = cd.sel_tau - cd.single_tau
R["sel_minus_single_tau"] = dict(median=float(dd.median()), ci=boot_ci_median(dd),
                                 p=float(wilcoxon(cd.sel_tau, cd.single_tau).pvalue))
cd.to_csv("results4/consensus_per_dataset.csv", index=False)
dd = cd.borda_tau - cd.single_tau
R["borda_vs_single_tau"] = dict(median=float(dd.median()), ci=boot_ci_median(dd),
                                p=float(wilcoxon(cd.borda_tau, cd.single_tau).pvalue))
R["H4_pass_borda"] = int(((cd.best_single_del - cd.borda_del) / cd.best_single_del <= 0.05).sum())
R["rel_loss_borda"] = summ((cd.best_single_del - cd.borda_del) / cd.best_single_del)

# Holm
keys = list(tests); adj = multipletests([tests[k]["p"] for k in keys], method="holm")[1]
for k, a in zip(keys, adj): tests[k]["p_holm"] = float(a)
R["tests"] = tests

# ------------------------------------------------- sensitivity to the tolerance epsilon
sens = []
for floor in [0.005, 0.01, 0.02, 0.03, None]:
    vals_tau, vals_j, nge2 = [], [], 0
    for n in cc18:
        f = folds[n][MODELS]; means = f.mean(); best = means.idxmax()
        se = f[best].std(ddof=1) / np.sqrt(len(f))
        kept = MODELS if floor is None else [m for m in MODELS if means[best] - means[m] <= max(floor, se)]
        if len(kept) < 2: continue
        nge2 += 1; ph = phi[n]; d = int(desc.loc[n, "d"]); null5 = P.jaccard_null(d, min(5, d // 2))
        cols = [c for c in ph.columns if c not in ("dataset", "model", "method", "seed", "in_set")]
        V = {(r.model, r.method, r.seed): r[cols].values.astype(float) for _, r in ph.iterrows()}
        t, j = [], []
        for e in METHODS:
            for s in range(5):
                for a, b in itertools.combinations(kept, 2):
                    t.append(P.tau_b(V[(a, e, s)], V[(b, e, s)]))
                    j.append(P.adj_jaccard(V[(a, e, s)], V[(b, e, s)], min(5, d // 2), null5))
        vals_tau.append(np.mean(t)); vals_j.append(np.mean(j))
    sens.append(dict(eps_floor="all four" if floor is None else floor, n_datasets=nge2,
                     tau_b=summ(vals_tau) if vals_tau else None, J5_adj=summ(vals_j) if vals_j else None))
R["eps_sensitivity"] = sens

# seed axis for all families (for Fig. 2 and by model)
seedall = []
for n in cc18:
    ph = phi[n]; cols = [c for c in ph.columns if c not in ("dataset", "model", "method", "seed", "in_set")]
    for (m, e), g in ph.groupby(["model", "method"]):
        V = [r[cols].values.astype(float) for _, r in g.sort_values("seed").iterrows()]
        seedall.append(dict(dataset=n, model=m, method=e,
                            tau=np.mean([P.tau_b(a, b) for a, b in itertools.combinations(V, 2)])))
seedall = pd.DataFrame(seedall)
R["seed_tau_allfam"] = {f"{m}|{e}": summ(g.tau) for (m, e), g in seedall.groupby(["model", "method"])}
R["n_seed_tau_eq1_xgb_shap"] = int((seedall[(seedall.model == "xgb") & (seedall.method == "shap")].tau > 0.9999).sum())

# ------------------------------------------------------------ case studies
case = {}
for n in CASE:
    if n not in names: continue
    ph = phi[n]; cols = [c for c in ph.columns if c not in ("dataset", "model", "method", "seed", "in_set")]
    o = ozet.loc[n]; kept = o.rashomon.split(","); lam = float(o.lam)
    mean_me = ph.groupby(["model", "method"])[cols].mean()
    fam = [m for m in MODELS if m in set(ph.model)]
    top = {}
    for m in fam:
        v = mean_me.loc[m].mean(axis=0)  # mean over methods and seeds
        top[m] = list(v.sort_values(ascending=False).index[:5])
    allp = [r[cols].values.astype(float) for _, r in ph[ph.model.isin(kept)].iterrows()]
    cs = pd.Series(P.consensus(allp, lam), index=cols)
    top["consensus"] = list(cs.sort_values(ascending=False).index[:5])
    # model x method rankings (1 = most important), all families
    rk = pd.DataFrame({f"{m}:{e}": pd.Series(rankdata(-mean_me.loc[(m, e)].values, method="average"), index=cols)
                       for m in fam for e in METHODS})
    spread = (rk.max(axis=1) - rk.min(axis=1)).sort_values(ascending=False)
    rkset = rk[[c for c in rk.columns if c.split(":")[0] in kept]]
    case[n] = dict(families_explained=fam, set=kept, lam=lam, d=len(cols), top5=top,
                   most_disagree=[(f, float(spread[f]), float(rk.loc[f].median())) for f in spread.index[:3]],
                   rank_ranges={f: [float(rk.loc[f].min()), float(rk.loc[f].max())] for f in cols},
                   rank_ranges_set={f: [float(rkset.loc[f].min()), float(rkset.loc[f].max())] for f in cols},
                   axis_means=pairs[pairs.dataset == n].groupby("axis")[["tau_b", "J5_adj"]].mean().to_dict())
    rk.to_csv(f"results4/ranks_{n}.csv")
    mm = ph.groupby("model")[cols].mean().loc[fam]
    case[n]["model_rank"] = {m: {f: float(r) for f, r in zip(cols, rankdata(-mm.loc[m].values, method="average"))} for m in fam}
R["case"] = case

# ------------------------------------------------------------------- figures
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
INK = "#333333"; GRID = "#e5e5e5"

# Fig. 1: pipeline diagram
fig, ax = plt.subplots(figsize=(3.4, 4.0)); ax.axis("off")
steps = ["Dataset (OpenML)", "Stratified split\n70% train / held-out ≤500",
         "4 families × 5×2 CV\nbalanced accuracy", r"Equivalent set $\mathcal{R}_\varepsilon$",
         "Refit × 5 seeds\nSHAP · LIME · permutation", r"Agreement: $J_k^{adj}$, $\tau_b$" + "\nmodel / method / seed",
         r"Consensus $C_j(\lambda)$" + "\nsplit-half stability, deletion"]
for i, s in enumerate(steps):
    y = 1 - i / len(steps)
    ax.text(0.5, y, s, ha="center", va="center", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=INK, lw=0.6), transform=ax.transAxes)
    if i < len(steps) - 1:
        ax.annotate("", xy=(0.5, y - 1 / len(steps) + 0.045), xytext=(0.5, y - 0.05), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK))
fig.savefig("figs4/fig1_pipeline.pdf", bbox_inches="tight"); plt.close(fig)

# Fig. 2: seed-to-seed tau_b, model x method (all families)
HATCH = {"shap": "", "lime": "////", "perm": "...."}
fig, ax = plt.subplots(figsize=(3.4, 2.4))
pos = 0; ticks = []
SEED_ORDER = ["lr", "xgb", "rf", "mlp"]  # deterministic | stochastic
for i, m in enumerate(SEED_ORDER):
    for j, e in enumerate(METHODS):
        x = i * 4 + j
        v = seedall[(seedall.model == m) & (seedall.method == e)].tau.dropna()
        bp = ax.boxplot(v, positions=[x], widths=0.7, patch_artist=True, showfliers=True,
                        flierprops=dict(marker="o", ms=2, mec=COL[e], mfc="none", mew=0.5),
                        medianprops=dict(color=INK, lw=0.8), whiskerprops=dict(lw=0.6, color=INK),
                        capprops=dict(lw=0.6, color=INK), boxprops=dict(lw=0.6, color=INK))
        bp["boxes"][0].set_facecolor(COL[e]); bp["boxes"][0].set_hatch(HATCH[e])
    ticks.append(i * 4 + 1)
ax.set_xticks(ticks); ax.set_xticklabels(["LR", "XGB", "RF", "MLP"])
ax.axvline(7, color="#777777", lw=0.7, ls="--")
import matplotlib.transforms as mtrans
_tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
ax.text(3, -0.11, "deterministic", ha="center", va="top", fontsize=7, color="#555555", transform=_tr)
ax.text(11, -0.11, "stochastic", ha="center", va="top", fontsize=7, color="#555555", transform=_tr)
ax.set_ylabel(r"Seed-to-seed Kendall's $\tau_b$"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
for e in METHODS: ax.bar(0, 0, color=COL[e], hatch=HATCH[e], edgecolor=INK, lw=0.6, label=ENAME[e])
ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
fig.savefig("figs4/fig2_seed_tau.pdf", bbox_inches="tight"); plt.close(fig)

# Fig. 3: (a) means per axis, (b) mixed-model coefficients
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[1, 1.4]))
labs = ["seed", "method", "model"]
for i, a in enumerate(labs):
    s = R["axis"][a]["tau_b"]; v = dax[dax.axis == {v: k for k, v in AX.items()}[a]].tau_b
    a1.scatter(np.full(len(v), i) + rng.uniform(-0.15, 0.15, len(v)), v, s=8, fc="none", ec="#2a78d6", lw=0.6)
    a1.errorbar(i, s["mean"], yerr=[[s["mean"] - s["ci"][0]], [s["ci"][1] - s["mean"]]], fmt="o", color=INK, ms=4, lw=0.8, capsize=2)
a1.set_xticks(range(3)); a1.set_xticklabels(["Seed", "Method", "Model"]); a1.set_ylabel(r"Mean $\tau_b$ per dataset")
a1.set_title("(a) Agreement by axis", fontsize=8, loc="left"); a1.yaxis.grid(True, color=GRID, lw=0.5); a1.set_axisbelow(True)
terms = [("C(axis)[T.method]", "Method axis (vs seed)"), ("C(axis)[T.model]", "Model axis (vs seed)"),
         ("logd", "log features (1 sd)"), ("corr", "Feature correlation (1 sd)"),
         ("logimb", "log imbalance (1 sd)"), ("logn", "log sample size (1 sd)")]
terms = [t for t in terms if t[0] in R["mixed"]]
for i, (k, lab) in enumerate(terms[::-1]):
    r = R["mixed"][k]
    a2.errorbar(r["coef"], i, xerr=[[r["coef"] - r["lo"]], [r["hi"] - r["coef"]]], fmt="o", color=INK, ms=4, lw=0.8, capsize=2)
a2.axvline(0, color="#999999", lw=0.6); a2.set_yticks(range(len(terms))); a2.set_yticklabels([t[1] for t in terms[::-1]])
a2.set_xlabel(r"Effect on instability $1-\tau_b$ (95% CI)"); a2.set_title("(b) Mixed-effects model", fontsize=8, loc="left")
a2.xaxis.grid(True, color=GRID, lw=0.5); a2.set_axisbelow(True)
fig.tight_layout(); fig.savefig("figs4/fig3_components.pdf", bbox_inches="tight"); plt.close(fig)

# Fig. 4: case studies, rank per model (mean over methods), eight leading features
present = [n for n in CASE if n in names]
fig, axs = plt.subplots(2, 2, figsize=(6.6, 6.4)) if len(present) == 4 else plt.subplots(1, len(present), figsize=(7.0, 3.4))
from matplotlib.patches import Rectangle
for ax, n in zip(np.atleast_1d(axs).ravel(), present):
    ph = phi[n]; cols = [c for c in ph.columns if c not in ("dataset", "model", "method", "seed", "in_set")]
    famf = [m for m in MODELS if m in set(ph.model)]
    mm = ph.groupby("model")[cols].mean().loc[famf]
    rk = mm.apply(lambda r: pd.Series(rankdata(-r.values, method="average"), index=cols), axis=1)
    feats = list(rk.mean(axis=0).sort_values().index[:8])
    M = rk[feats].T.values
    ax.imshow(M, cmap="Blues_r", vmin=1, vmax=len(cols), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] <= len(cols) / 3 else INK)
    kept = case[n]["set"]
    for j, m in enumerate(famf):
        if m not in kept:
            ax.add_patch(Rectangle((j - 0.5, -0.5), 1, len(feats), facecolor="white", alpha=0.55, edgecolor="none"))
            ax.add_patch(Rectangle((j - 0.5, -0.5), 1, len(feats), fill=False, hatch="////", edgecolor="#9a9a9a", lw=0))
    ax.set_xticks(range(len(famf))); ax.set_xticklabels([("*" if m in kept else "") + m.upper() for m in famf], fontsize=7.5, rotation=45, ha="right")
    for lab, m in zip(ax.get_xticklabels(), famf):
        if m not in kept: lab.set_color("#8a8a8a")
    ax.set_yticks(range(len(feats))); ax.set_yticklabels([f[:22] for f in feats], fontsize=7)
    ax.set_title({"german_credit": "German Credit", "adult": "Adult", "compas": "COMPAS", "cc18_37": "Pima diabetes"}[n], fontsize=9)
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig("figs4/fig4_cases.pdf", bbox_inches="tight"); plt.close(fig)

dax.to_csv("results4/axis_per_dataset.csv", index=False); seedall.to_csv("results4/seed_tau_allfam.csv", index=False)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agg4_extra.py")).read())
json.dump(R, open("results4/results.json", "w"), indent=1, default=float)
print(json.dumps({k: R[k] for k in ["n_cc18", "axis", "tests", "eps_sensitivity", "lambda_counts", "H4_pass_sel", "H4_pass_c0"]}, indent=1, default=float)[:6000])
