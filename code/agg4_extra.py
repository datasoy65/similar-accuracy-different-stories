# Run by agg4.py through exec; uses the variables of agg4.py (pp, dax, desc, phi, cc18, ...).
# Further analyses: seed groups, model vs method axis, RBO, association descriptor,
# permutation importance on 100 instances, tuned models.
import os, glob, itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr

FEATS = lambda ph: [c for c in ph.columns if c not in ("dataset", "model", "method", "seed", "in_set")]
DET, STO = ["lr", "xgb"], ["rf", "mlp"]

# ---------------------------------------------------------------- A. seed axis: deterministic / stochastic families
sp = pp[pp.axis == "tohum"].copy(); sp["model"] = sp.pair.str.split(":").str[0]
sp["grp"] = np.where(sp.model.isin(DET), "det", "sto")
g = sp.groupby(["dataset", "grp"])[["tau_b", "J5_adj"]].mean().reset_index()
R["seed_by_group_inset"] = {k: {m: summ(v[m]) for m in ["tau_b", "J5_adj"]} for k, v in g.groupby("grp")}
both = g.pivot(index="dataset", columns="grp", values="tau_b").dropna()
if len(both) >= 5:
    d = both["sto"] - both["det"]
    R["seed_group_diff_inset"] = dict(n=int(len(both)), median=float(d.median()), ci=boot_ci_median(d),
                                      p=float(wilcoxon(both["sto"], both["det"]).pvalue))
sa = seedall.copy(); sa["grp"] = np.where(sa.model.isin(DET), "det", "sto")
ga = sa.groupby(["dataset", "grp"]).tau.mean().unstack()
d = ga["sto"] - ga["det"]
R["seed_by_group_allfam"] = {k: summ(ga[k]) for k in ["det", "sto"]}
R["seed_group_diff_allfam"] = dict(n=int(len(ga)), median=float(d.median()), ci=boot_ci_median(d),
                                   p=float(wilcoxon(ga["sto"], ga["det"]).pvalue))

# ---------------------------------------------------------------- B. model axis against method axis
for m in ["J5_adj", "tau_b"]:
    w = dax.pivot(index="dataset", columns="axis", values=m).dropna(subset=["model", "yontem"])
    d = w["model"] - w["yontem"]
    R[f"model_vs_method_{m}"] = dict(n=int(len(w)), median=float(d.median()), ci=boot_ci_median(d),
                                     p=float(wilcoxon(w["model"], w["yontem"]).pvalue))


# ---------------------------------------------------------------- C. RBO (p = 0.9), sensitivity analysis
def rbo(a, b, p=0.9):
    """Extrapolated RBO for complete rankings (Webber et al. 2010, Eq. 32)."""
    ra, rb = list(np.argsort(-a, kind="stable")), list(np.argsort(-b, kind="stable"))
    d = len(ra); sa_, sb_ = set(), set(); s = 0.0; X = 0
    for k in range(1, d + 1):
        x, y = ra[k - 1], rb[k - 1]
        if x == y:
            X += 1
        else:
            X += (x in sb_) + (y in sa_)
        sa_.add(x); sb_.add(y)
        s += X / k * p ** k
    return X / d * p ** d + (1 - p) / p * s


rows = []
for n in cc18:
    ph = phi[n]; cols = FEATS(ph)
    V = {(r.model, r.method, int(r.seed)): r[cols].values.astype(float) for _, r in ph.iterrows()}
    pr = pd.read_csv(f"out3/{n}.csv")
    for r in pr.itertuples():
        a, b = eval(r.a), eval(r.b)
        rows.append(dict(dataset=n, axis=r.axis, rbo=rbo(V[a], V[b])))
rb = pd.DataFrame(rows).groupby(["dataset", "axis"]).rbo.mean().unstack()
R["rbo_axis"] = {AX[k]: summ(rb[k]) for k in ["model", "yontem", "tohum"]}
w = rb.dropna(subset=["model", "tohum"]); d = w["model"] - w["tohum"]
R["rbo_model_vs_seed"] = dict(n=int(len(w)), median=float(d.median()), ci=boot_ci_median(d),
                              p=float(wilcoxon(w["model"], w["tohum"]).pvalue))
d = rb["yontem"] - rb["tohum"]
R["rbo_method_vs_seed"] = dict(n=int(len(rb)), median=float(d.median()), p=float(wilcoxon(rb["yontem"], rb["tohum"]).pvalue))


# ---------------------------------------------------------------- D. mixed-type association descriptor
def cramers_v(x, y):
    t = pd.crosstab(x, y).values
    if t.shape[0] < 2 or t.shape[1] < 2: return np.nan
    n = t.sum(); e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    chi2 = ((t - e) ** 2 / e).sum()
    return float(np.sqrt(chi2 / n / (min(t.shape) - 1)))


def corr_ratio(cat, num):
    df = pd.DataFrame({"c": cat, "v": num}).dropna()
    if df.c.nunique() < 2 or df.v.var() == 0: return np.nan
    m = df.v.mean(); ss_b = sum(len(g) * (g.v.mean() - m) ** 2 for _, g in df.groupby("c", observed=True))
    return float(np.sqrt(ss_b / ((df.v - m) ** 2).sum()))


assoc = {}
if os.path.exists("results4/assoc_cache.csv"):
    assoc = pd.read_csv("results4/assoc_cache.csv").set_index("dataset").assoc.to_dict()
for n in cc18:
    if n in assoc: continue
    X, _ = P.load_openml(int(desc.loc[n, "did"]))
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    vals = []
    for a, b in itertools.combinations(X.columns, 2):
        if a in num and b in num:
            v = abs(X[[a, b]].corr(method="spearman").iloc[0, 1])
        elif a not in num and b not in num:
            v = cramers_v(X[a], X[b])
        else:
            c, u = (a, b) if a not in num else (b, a)
            v = corr_ratio(X[c], X[u])
        if v == v: vals.append(v)
    assoc[n] = float(np.mean(vals)) if vals else np.nan
pd.DataFrame({"dataset": list(assoc), "assoc": list(assoc.values())}).to_csv("results4/assoc_cache.csv", index=False)
md["assoc"] = md.dataset.map(assoc)
md["assoc_z"] = (md.assoc - md.assoc.mean()) / md.assoc.std(ddof=0)
fit2 = smf.mixedlm("inst ~ C(axis) + logd + assoc_z + logimb + logn", md, groups=md["dataset"]).fit(reml=True)
ci2 = fit2.conf_int()
R["mixed_assoc"] = {k: dict(coef=float(fit2.params[k]), lo=float(ci2.loc[k, 0]), hi=float(ci2.loc[k, 1]),
                            p=float(fit2.pvalues[k])) for k in fit2.params.index if k != "Group Var"}
dd_ = pd.DataFrame({"a": [assoc[n] for n in cc18], "s": [desc.loc[n, "mean_abs_spearman"] for n in cc18]})
R["assoc_vs_spearman_rho"] = float(spearmanr(dd_.a, dd_.s).statistic)
R["assoc_desc"] = summ(dd_.a)

# ---------------------------------------------------------------- E. permutation importance on the same 100 instances
pr_rows, seed_rows = [], []
for n in cc18:
    f = f"out_check/{n}_permraw_n100.csv"
    if not os.path.exists(f): continue
    p100 = pd.read_csv(f); ph = phi[n]; cols = FEATS(ph); d = int(desc.loc[n, "d"])
    for c in cols: p100[c] = 0.0
    for i_ in p100.index:
        p100.loc[i_, cols] = P.normalise(p100.loc[i_, [f"raw__{c}" for c in cols]].values.astype(float))
    null5 = P.jaccard_null(d, min(5, d // 2))
    V = {(r.model, r.method, int(r.seed)): r[cols].values.astype(float) for _, r in ph.iterrows()}
    V.update({(r["model"], "perm100", int(r["seed"])): r[cols].values.astype(float) for _, r in p100.iterrows()})
    kept = sorted(set(p100.model))
    for m in kept:
        for s in range(5):
            for e in ["shap", "lime"]:
                for pm in ["perm", "perm100"]:
                    pr_rows.append(dict(dataset=n, pair=f"{e}-{pm}", tau=P.tau_b(V[(m, e, s)], V[(m, pm, s)]),
                                        J5=P.adj_jaccard(V[(m, e, s)], V[(m, pm, s)], min(5, d // 2), null5)))
        for pm in ["perm", "perm100"]:
            for a, b in itertools.combinations(range(5), 2):
                seed_rows.append(dict(dataset=n, method=pm, tau=P.tau_b(V[(m, pm, a)], V[(m, pm, b)])))
if pr_rows:
    q = pd.DataFrame(pr_rows).groupby(["dataset", "pair"])[["tau", "J5"]].mean().reset_index()
    R["perm100"] = {p_: {m: summ(g_[m]) for m in ["tau", "J5"]} for p_, g_ in q.groupby("pair")}
    R["perm100_n"] = int(q.dataset.nunique())
    sq = pd.DataFrame(seed_rows).groupby(["dataset", "method"]).tau.mean().unstack()
    R["perm100_seed"] = {k: summ(sq[k]) for k in ["perm", "perm100"]}
    # method-axis mean with perm100 instead of perm (three method pairs per dataset)
    alt = []
    for n_, g_ in pd.DataFrame(pr_rows).groupby("dataset"):
        sl = pp[(pp.dataset == n_) & (pp.axis == "yontem") & (pp.pair == "shap-lime")][["tau_b", "J5_adj"]].mean()
        o100 = g_[g_.pair.str.endswith("perm100")][["tau", "J5"]].mean()
        o500 = g_[~g_.pair.str.endswith("perm100")][["tau", "J5"]].mean()
        alt.append(dict(dataset=n_, J5_100=(sl.J5_adj + 2 * o100.J5) / 3, J5_500=(sl.J5_adj + 2 * o500.J5) / 3,
                        tau_100=(sl.tau_b + 2 * o100.tau) / 3, tau_500=(sl.tau_b + 2 * o500.tau) / 3))
    alt = pd.DataFrame(alt)
    R["method_axis_perm100"] = {c: summ(alt[c]) for c in ["J5_100", "J5_500", "tau_100", "tau_500"]}

# ---------------------------------------------------------------- F. tuned models
tn = sorted(os.path.basename(f)[:-9] for f in glob.glob("out_tuned3/*_desc.csv"))
if tn:
    rows = []
    for n in tn:
        for lab, folder in [("default", "out3"), ("tuned", "out_tuned3")]:
            pr = pd.read_csv(f"{folder}/{n}.csv"); pf = pd.read_csv(f"{folder}/{n}_perf.csv")
            row = dict(dataset=n, cfg=lab, n_set=int(pf.in_set.sum()), best_ba=float(pf.ba_mean.max()))
            for ax_ in ["model", "yontem", "tohum"]:
                s_ = pr[pr.axis == ax_]
                row[f"{AX[ax_]}_J5"] = float(s_.J5_adj.mean()) if len(s_) else np.nan
                row[f"{AX[ax_]}_tau"] = float(s_.tau_b.mean()) if len(s_) else np.nan
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv("results4/tuned_vs_default.csv", index=False)
    R["tuned_n"] = len(tn)
    tw = T.pivot(index="dataset", columns="cfg")
    out = {}
    for c in ["best_ba", "n_set", "model_J5", "method_J5", "seed_J5", "model_tau", "method_tau", "seed_tau"]:
        x = tw[c].dropna()
        d = x["tuned"] - x["default"]
        out[c] = dict(n=int(len(x)), default=float(x["default"].mean()), tuned=float(x["tuned"].mean()),
                      median_diff=float(d.median()),
                      p=float(wilcoxon(x["tuned"], x["default"]).pvalue) if len(x) >= 5 and (d != 0).any() else np.nan)
    out["n_set_ge2_default"] = int((tw["n_set"]["default"] >= 2).sum())
    out["n_set_ge2_tuned"] = int((tw["n_set"]["tuned"] >= 2).sum())
    fam = {}
    for m in MODELS:
        fam[m] = dict(default=int(sum(pd.read_csv(f"out3/{n}_perf.csv").set_index("model").loc[m, "in_set"] for n in tn)),
                      tuned=int(sum(pd.read_csv(f"out_tuned3/{n}_perf.csv").set_index("model").loc[m, "in_set"] for n in tn)))
    out["family_in_set"] = fam
    R["tuned"] = out
    # with tuned models, are the model and method axes still below the seed axis?
    tt = T[T.cfg == "tuned"].set_index("dataset")
    x = tt[["model_J5", "seed_J5"]].dropna()
    if len(x) >= 5:
        R["tuned_model_vs_seed"] = dict(n=int(len(x)), median=float((x.model_J5 - x.seed_J5).median()),
                                        p=float(wilcoxon(x.model_J5, x.seed_J5).pvalue))
    x = tt[["method_J5", "seed_J5"]].dropna()
    R["tuned_method_vs_seed"] = dict(n=int(len(x)), median=float((x.method_J5 - x.seed_J5).median()),
                                     p=float(wilcoxon(x.method_J5, x.seed_J5).pvalue))



# ================================================================ control and sensitivity analyses
from scipy.stats import t as tdist, spearmanr as _spr

# H1. Equivalence check: corrected paired test (Nadeau & Bengio 2003), repeated 5-fold CV x 2, J=10, n_test/n_train=1/4
eq_rows = []
for n in cc18:
    fo = folds[n][MODELS]; best = fo.mean().idxmax()
    kept_ = ozet.loc[n, "rashomon"].split(",")
    for m in MODELS:
        if m == best: continue
        dlt = (fo[best] - fo[m]).values; J = len(dlt)
        se_c = np.sqrt((1 / J + 0.25) * dlt.var(ddof=1))
        upper = dlt.mean() + tdist.ppf(0.95, J - 1) * se_c
        eq_rows.append(dict(dataset=n, model=m, in_set=m in kept_, diff=dlt.mean(), se_corr=se_c, upper95=upper,
                            p_diff=float(2 * tdist.sf(abs(dlt.mean() / se_c), J - 1)) if se_c > 0 else np.nan))
EQ = pd.DataFrame(eq_rows); EQ.to_csv("results4/equivalence.csv", index=False)
ins = EQ[EQ.in_set]
R["equiv"] = dict(n_pairs_in_set=int(len(ins)), n_pairs_out=int((~EQ.in_set).sum()),
                  pass_002=int((ins.upper95 < 0.02).sum()), pass_003=int((ins.upper95 < 0.03).sum()), pass_005=int((ins.upper95 < 0.05).sum()),
                  sig_diff_in_set=int((ins.p_diff < 0.05).sum()), median_upper=float(ins.upper95.median()),
                  naive_vs_corr_se_ratio=float(np.sqrt(1 / 10) / np.sqrt(1 / 10 + 0.25)))
# datasets with at least one further family confirmed within the 0.03 margin
ok = ins[ins.upper95 < 0.03].dataset.unique()
R["equiv"]["datasets_model_axis_passing_003"] = int(len(ok))
if len(ok) >= 5:
    w_ = dax[dax.dataset.isin(ok)].pivot(index="dataset", columns="axis", values="J5_adj").dropna(subset=["model"])
    R["equiv"]["J5_on_passing"] = {AX[k]: float(w_[k].mean()) for k in ["model", "yontem", "tohum"]}
    R["equiv"]["n_on_passing"] = int(len(w_))

# H2. Common subset of datasets on which the model axis exists
common = dax[dax.axis == "model"].dataset.unique()
dc = dax[dax.dataset.isin(common)]
R["common"] = {AX[a_]: {m: summ(dc[dc.axis == a_][m]) for m in ["tau_b", "J3_adj", "J5_adj", "J10_adj"]} for a_ in ["model", "yontem", "tohum"]}
R["common_n"] = int(len(common))
wc = dc.pivot(index="dataset", columns="axis", values="J5_adj")
R["common_method_vs_seed"] = dict(median=float((wc.yontem - wc.tohum).median()), p=float(wilcoxon(wc.yontem, wc.tohum).pvalue))

# H3. low-dimensional datasets and ties
R["n_d_lt10"] = int((desc.loc[cc18, "d"] < 10).sum()); R["n_d_lt6"] = int((desc.loc[cc18, "d"] < 6).sum()); R["n_d_lt20"] = int((desc.loc[cc18, "d"] < 20).sum())
ties = tot = 0
for n in cc18:
    ph = phi[n]; cols = FEATS(ph); k_ = min(5, len(cols) // 2)
    for r_ in ph[cols].values.astype(float):
        s_ = np.sort(r_)[::-1]; tot += 1; ties += int(s_[k_ - 1] == s_[k_])
R["ties_k5"] = [int(ties), int(tot)]

# H4. permutation vectors with a negative raw sum (main analysis)
pr_ = pd.concat([pd.read_csv(f) for f in glob.glob("out_check/*_permraw.csv")])
pr_["cc18"] = pr_.dataset.isin(cc18)
R["perm_neg"] = dict(total=int(len(pr_)), neg=int((pr_.raw_sum < 0).sum()), neg_in_set=int(((pr_.raw_sum < 0) & pr_.in_set).sum()),
                     datasets=int(pr_[pr_.raw_sum < 0].dataset.nunique()), datasets_in_set=int(pr_[(pr_.raw_sum < 0) & pr_.in_set].dataset.nunique()),
                     small=int((pr_.raw_sum.abs() < 0.01).sum()), max_abs_diff=float(pr_.max_abs_diff.max()),
                     by_model={m: int(((pr_.raw_sum < 0) & (pr_.model == m)).sum()) for m in MODELS})
# comparison of the old (v2) and new (v3) outputs
old = pd.concat([pd.read_csv(f"out2/{n}.csv") for n in cc18]).groupby(["dataset", "axis"])[["tau_b", "J5_adj"]].mean().groupby("axis").mean()
R["v2_axis"] = {AX[k]: {m: float(old.loc[k, m]) for m in ["tau_b", "J5_adj"]} for k in old.index}

# H5. local fit of LIME
lf = pd.concat([pd.read_csv(f) for f in glob.glob("out_check/*_limefit.csv")])
lf = lf[lf.dataset.isin(cc18)]
per = lf.groupby(["dataset", "model"]).score.median().reset_index()
R["lime_fit"] = dict(median=float(lf.score.median()), q1=float(lf.score.quantile(0.25)), q3=float(lf.score.quantile(0.75)),
                     share_below_05=float((lf.score < 0.5).mean()), n_datasets=int(lf.dataset.nunique()),
                     by_model={m: float(lf[lf.model == m].score.median()) for m in MODELS if (lf.model == m).any()})
dm = per.groupby("dataset").score.median()
sl = pp[(pp.axis == "yontem") & (pp.pair == "shap-lime")].groupby("dataset").tau_b.mean()
jj = pd.concat([dm, sl], axis=1).dropna()
R["lime_fit_vs_shaplime"] = dict(rho=float(_spr(jj.iloc[:, 0], jj.iloc[:, 1]).statistic), p=float(_spr(jj.iloc[:, 0], jj.iloc[:, 1]).pvalue), n=int(len(jj)))

# H6. SHAP configuration control
sc_ = [pd.read_csv(f) for f in glob.glob("out_check/*_shapctrl.csv") if os.path.getsize(f) > 5]  # empty file: multiclass dataset with only tree models in the set
if sc_:
    sc = pd.concat(sc_); sc = sc[sc.dataset.isin(cc18)]
    rows_ = []
    for (n, m, s_), g in sc.groupby(["dataset", "model", "seed"]):
        cols = FEATS(phi[n]); cols = [c for c in cols if c in g.columns]
        if m in ("xgb", "rf"):
            a_ = g[g.cfg == "raw_pathdep"][cols].values[0]; b_ = g[g.cfg == "prob_interv"][cols].values[0]
            stored = phi[n][(phi[n].model == m) & (phi[n].method == "shap") & (phi[n].seed == s_)][cols].values[0].astype(float)
            d_ = len(cols)
            rows_.append(dict(dataset=n, model=m, seed=s_, kind="tree", tau=P.tau_b(a_, b_),
                              J5=P.adj_jaccard(a_, b_, min(5, d_ // 2), P.jaccard_null(d_, min(5, d_ // 2))), check=float(np.abs(a_ - stored).max())))
        else:
            a_ = g[g.cfg == "kernel_200"][cols].values[0]; b_ = g[g.cfg == "kernel_1000"][cols].values[0]; d_ = len(cols)
            rows_.append(dict(dataset=n, model=m, seed=s_, kind="kernel", tau=P.tau_b(a_, b_),
                              J5=P.adj_jaccard(a_, b_, min(5, d_ // 2), P.jaccard_null(d_, min(5, d_ // 2))), check=np.nan))
    SC = pd.DataFrame(rows_); SC.to_csv("results4/shap_control.csv", index=False)
    tr_ = SC[(SC.kind == "tree")]
    R["shapctrl"] = dict(xgb=summ(tr_[tr_.model == "xgb"].groupby("dataset").tau.mean()) if (tr_.model == "xgb").any() else None,
                         xgb_J5=summ(tr_[tr_.model == "xgb"].groupby("dataset").J5.mean()) if (tr_.model == "xgb").any() else None,
                         rf=summ(tr_[tr_.model == "rf"].groupby("dataset").tau.mean()) if (tr_.model == "rf").any() else None,
                         kernel=summ(SC[SC.kind == "kernel"].groupby("dataset").tau.mean()),
                         kernel_J5=summ(SC[SC.kind == "kernel"].groupby("dataset").J5.mean()),
                         check_max=float(tr_.check.max()))
    # model axis with XGBoost explained on the probability scale, interventional (binary, XGBoost in the set)
    mrows = []
    for n, g in sc[(sc.model == "xgb")].groupby("dataset"):
        ph = phi[n]; cols = FEATS(ph); d_ = len(cols); kept_ = ozet.loc[n, "rashomon"].split(",")
        null5 = P.jaccard_null(d_, min(5, d_ // 2))
        for other in [m for m in kept_ if m != "xgb"]:
            for s_ in range(5):
                o = ph[(ph.model == other) & (ph.method == "shap") & (ph.seed == s_)][cols].values[0].astype(float)
                x0 = g[(g.seed == s_) & (g.cfg == "raw_pathdep")][cols].values[0]; x1 = g[(g.seed == s_) & (g.cfg == "prob_interv")][cols].values[0]
                mrows.append(dict(dataset=n, tau0=P.tau_b(x0, o), tau1=P.tau_b(x1, o),
                                  J0=P.adj_jaccard(x0, o, min(5, d_ // 2), null5), J1=P.adj_jaccard(x1, o, min(5, d_ // 2), null5)))
    if mrows:
        MR = pd.DataFrame(mrows).groupby("dataset").mean()
        R["shapctrl_modelaxis"] = dict(n=int(len(MR)), tau0=float(MR.tau0.mean()), tau1=float(MR.tau1.mean()),
                                       J0=float(MR.J0.mean()), J1=float(MR.J1.mean()),
                                       p=float(wilcoxon(MR.tau1, MR.tau0).pvalue) if len(MR) >= 5 else np.nan)

# H7. sources of seed variation
scf = glob.glob("out_seedctrl/*.csv")
if scf:
    rows_ = []
    for f in scf:
        S_ = pd.read_csv(f); n = S_.dataset.iloc[0]; cols = FEATS(phi[n]); d_ = len(cols); null5 = P.jaccard_null(d_, min(5, d_ // 2))
        for (m, e, src), g in S_.groupby(["model", "method", "source"]):
            V_ = g.sort_values("rep")[cols].values.astype(float)
            prs = list(itertools.combinations(range(len(V_)), 2))
            rows_.append(dict(dataset=n, model=m, method=e, source=src, tau=np.mean([P.tau_b(V_[i], V_[j]) for i, j in prs]),
                              J5=np.mean([P.adj_jaccard(V_[i], V_[j], min(5, d_ // 2), null5) for i, j in prs])))
    SD = pd.DataFrame(rows_); SD.to_csv("results4/seed_sources.csv", index=False)
    R["seedsrc_n"] = int(SD.dataset.nunique())
    R["seedsrc"] = {}
    for src in ["train", "expl", "inst"]:
        for e in ["shap", "lime", "perm"]:
            q = SD[(SD.source == src) & (SD.method == e)]
            if len(q): R["seedsrc"][f"{src}|{e}"] = dict(tau=float(q.groupby("dataset").tau.mean().mean()), J5=float(q.groupby("dataset").J5.mean().mean()), n=int(q.dataset.nunique()))
    for src in ["train", "expl", "inst"]:
        q = SD[SD.source == src]
        R["seedsrc"][src] = dict(tau=float(q.groupby("dataset").tau.mean().mean()), J5=float(q.groupby("dataset").J5.mean().mean()), n=int(q.dataset.nunique()))
    # stochastic families only (RF, MLP): comparison of the sources
    st = SD[SD.model.isin(["rf", "mlp"])].groupby(["dataset", "source"]).tau.mean().unstack()
    R["seedsrc_sto"] = {c: float(st[c].mean()) for c in st.columns}
    R["seedsrc_sto_n"] = int(len(st.dropna()))
    main_seed = pp[(pp.axis == "tohum") & pp.dataset.isin(SD.dataset.unique())].groupby("dataset").tau_b.mean()
    R["seedsrc_main_seed_tau"] = float(main_seed.mean())

# H8. repeated splits
sp_names = sorted(os.path.basename(f)[:-9] for f in glob.glob("out_split3_1/*_desc.csv") if os.path.exists(f.replace("out_split3_1", "out_split3_2")))
if sp_names:
    rows_ = []
    for n in sp_names:
        for s_, folder in [(0, "out3"), (1, "out_split3_1"), (2, "out_split3_2")]:
            pr = pd.read_csv(f"{folder}/{n}.csv"); oz_ = pd.read_csv(f"{folder}/{n}_ozet.csv")
            row = dict(dataset=n, split=s_, set=oz_.rashomon.iloc[0])
            for ax_ in ["model", "yontem", "tohum"]:
                q = pr[pr.axis == ax_]
                row[f"{AX[ax_]}_J5"] = float(q.J5_adj.mean()) if len(q) else np.nan
                row[f"{AX[ax_]}_tau"] = float(q.tau_b.mean()) if len(q) else np.nan
            rows_.append(row)
    SPL = pd.DataFrame(rows_); SPL.to_csv("results4/splits.csv", index=False)
    o = dict(n=len(sp_names))
    for c in ["model_J5", "method_J5", "seed_J5", "model_tau", "method_tau", "seed_tau"]:
        o[c] = {str(s_): float(g[c].mean()) for s_, g in SPL.groupby("split")}
        o[c + "_sd"] = float(SPL.groupby("dataset")[c].std(ddof=1).mean())
    o["set_identical"] = int(SPL.groupby("dataset").set.nunique().eq(1).sum())
    o["n_model_axis"] = {str(s_): int(g.model_J5.notna().sum()) for s_, g in SPL.groupby("split")}
    okm = SPL.dropna(subset=["model_J5"])
    o["seed_gt_model"] = [int((okm.seed_J5 > okm.model_J5).sum()), int(len(okm))]
    o["seed_gt_method"] = [int((SPL.seed_J5 > SPL.method_J5).sum()), int(len(SPL))]
    R["splits"] = o

# H9. Borda (mean rank): stability gain and fidelity loss per dataset
cdf = pd.read_csv("results4/consensus_per_dataset.csv")
cdf["borda_gain"] = cdf.borda_tau - cdf.single_tau
cdf["borda_loss"] = (cdf.best_single_del - cdf.borda_del) / cdf.best_single_del
R["borda_tradeoff"] = dict(gain_pos=int((cdf.borda_gain > 0).sum()), both=int(((cdf.borda_gain > 0) & (cdf.borda_loss <= 0.05)).sum()),
                           gain_but_loss=int(((cdf.borda_gain > 0) & (cdf.borda_loss > 0.05)).sum()), n=int(len(cdf)),
                           rho=float(_spr(cdf.borda_gain, cdf.borda_loss).statistic))
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.axhline(0.05, color="#999999", lw=0.7, ls="--"); ax.axvline(0, color="#999999", lw=0.7)
ax.scatter(cdf.borda_gain, cdf.borda_loss, s=12, fc="none", ec="#2a78d6", lw=0.8)
ax.set_xlabel(r"Stability gain of mean rank ($\Delta\tau_b$ vs single)"); ax.set_ylabel("Relative fidelity loss vs best single")
ax.text(0.98, 0.06, "tolerance 5%", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color="#555555")
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
fig.savefig("figs4/fig5_borda.pdf", bbox_inches="tight"); plt.close(fig)

# H10. feature-count effect with top-weighted outcomes (1 - J5adj and 1 - RBO)
md2 = md.copy(); md2["axis_s"] = md2.axis.astype(str)
md2["inst_j5"] = 1 - md2["J5_adj"]
rbl = rb.stack().reset_index(); rbl.columns = ["dataset", "axis_s", "rbo"]; rbl["axis_s"] = rbl.axis_s.map(AX)
md2 = md2.merge(rbl, on=["dataset", "axis_s"], how="left"); md2["inst_rbo"] = 1 - md2.rbo
R["mixed_top"] = {}
for y_ in ["inst_j5", "inst_rbo"]:
    f_ = smf.mixedlm(f"{y_} ~ C(axis) + logd + corr + logimb + logn", md2.dropna(subset=[y_]), groups=md2.dropna(subset=[y_])["dataset"]).fit(reml=True)
    c_ = f_.conf_int()
    R["mixed_top"][y_] = {k: dict(coef=float(f_.params[k]), lo=float(c_.loc[k, 0]), hi=float(c_.loc[k, 1]), p=float(f_.pvalues[k]))
                          for k in ["logd", "corr", "logimb", "logn"]}

# H11. COMPAS with conceptual feature groups
if os.path.exists("out_check/compas_grouped_desc.csv"):
    gph = pd.read_csv("out_check/compas_grouped_phi.csv"); gcols = FEATS(gph)
    gk = pd.read_csv("out_check/compas_grouped_ozet.csv").rashomon.iloc[0].split(",")
    gmm = gph[gph.model.isin(gk)].groupby("model")[gcols].mean()
    grk = gmm.apply(lambda r: pd.Series(rankdata(-r.values, method="average"), index=gcols), axis=1)
    rk_all = gph[gph.model.isin(gk)].groupby(["model", "method"])[gcols].mean().apply(lambda r: pd.Series(rankdata(-r.values, method="average"), index=gcols), axis=1)
    gpr = pd.read_csv("out_check/compas_grouped.csv")
    R["compas_grouped"] = dict(set=gk, d=len(gcols), rank_by_model={m: {f: float(grk.loc[m, f]) for f in gcols} for m in grk.index},
                               range_in_set={f: [float(rk_all[f].min()), float(rk_all[f].max())] for f in gcols},
                               axis={k: {m: float(v) for m, v in g_.items()} for k, g_ in gpr.groupby("axis")[["tau_b", "J5_adj"]].mean().iterrows()},
                               perf={r.model: float(r.ba_mean) for r in pd.read_csv("out_check/compas_grouped_perf.csv").itertuples()})

print("extra analyses done", flush=True)
