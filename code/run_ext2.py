"""Main experiment for one dataset (pipeline version 2; outputs in out2/).
Calls the pipeline functions unchanged, writes the table of pairwise agreements
(<out>.csv) and the summary (<out>_ozet.csv, "ozet" = summary), and also saves:
 - the importance vector phi for every (model, method, seed)  -> <out>_phi.csv
 - mean/sd of cross-validated balanced accuracy per model     -> <out>_perf.csv
 - fold scores of the repeated cross-validation               -> <out>_folds.csv
 - split-half stability and deletion fidelity of consensus/Borda -> <out>_cons.csv
 - dataset descriptors                                        -> <out>_desc.csv
rebuild_v3.py turns these outputs into the final version-3 outputs in out3/.
"""
import argparse, itertools, json, sys, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
import aciklama_kararsizligi_pipeline_v2 as P


def load(did):
    return P.load_openml(did)


def descriptors(X, y):
    codes = X.copy()
    for c in codes.columns:
        if not pd.api.types.is_numeric_dtype(codes[c]):
            codes[c] = codes[c].astype("category").cat.codes.replace(-1, np.nan)
    codes = codes.astype(float)
    if codes.shape[1] > 1:
        rho = codes.corr(method="spearman").abs().values
        iu = np.triu_indices_from(rho, 1)
        mc = float(np.nanmean(rho[iu]))
    else:
        mc = np.nan
    cnt = np.bincount(y)
    cnt = cnt[cnt > 0]
    return dict(n=len(X), d=X.shape[1], n_classes=len(cnt),
                imbalance=float(cnt.max() / cnt.min()), mean_abs_spearman=mc)


def deletion_auc(pipe, Xte, yte, order, kmax):
    """Replace the top-k features of the ranking by their mean (numeric) or mode
    (categorical); mean balanced-accuracy drop over k = 1..kmax (higher = more faithful)."""
    base = balanced_accuracy_score(yte, pipe.predict(Xte))
    drops = []
    for k in range(1, kmax + 1):
        Xd = Xte.copy()
        for j in order[:k]:
            c = Xte.columns[j]
            if pd.api.types.is_numeric_dtype(Xte[c]):
                Xd[c] = Xte[c].mean()
            else:
                md = Xte[c].mode(dropna=True)
                Xd[c] = md.iloc[0] if len(md) else np.nan
        drops.append(base - balanced_accuracy_score(yte, pipe.predict(Xd)))
    return float(np.mean(drops))


def borda(phis):
    R = np.vstack([rankdata(p) for p in phis])  # high importance -> high rank
    return R.mean(axis=0)


def jadj5(a, b, d, null5):
    return P.adj_jaccard(a, b, min(5, d // 2), null5)


def run(did, name, n_seeds, models, methods, out, extra=None):
    t0 = time.time()
    X, y = load(did)
    d = X.shape[1]
    desc = descriptors(X, y); desc.update(dataset=name, did=did)

    # version 2: split first, form the near-equivalent set on the training part only
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    if len(Xte) > P.N_EXPLAIN:
        Xte, _, yte, _ = train_test_split(Xte, yte, train_size=P.N_EXPLAIN, stratify=yte, random_state=0)
    kept, means, eps, scores, best = P.rashomon_set(models, Xtr, ytr)
    perf = pd.DataFrame([dict(dataset=name, model=m, ba_mean=scores[m].mean(),
                              ba_sd=scores[m].std(ddof=1), in_set=m in kept,
                              best=m == best, eps=eps) for m in models])
    print(f"[{name}] BA {means} eps={eps:.4f} set={kept}", flush=True)

    phi, pipes0 = {}, {}
    explain_models = [m for m in models if m in kept or extra is None or m in extra]
    for m in explain_models:  # extra families for sensitivity analyses; the primary analysis uses only `kept`
        for s in range(n_seeds):
            t1 = time.time()
            pipe = P.build(m, Xtr, s).fit(Xtr, ytr)
            if s == 0:
                pipes0[m] = pipe
            for e in methods:
                phi[(m, e, s)] = P.explain(e, pipe, Xtr, Xte, yte, s)
            print(f"  {m} seed{s} {time.time()-t1:.0f}s", flush=True)

    rows = []
    nulls = {k: P.jaccard_null(d, min(k, d // 2)) for k in P.K_LIST}
    phi_all = phi
    phi = {k: v for k, v in phi_all.items() if k[0] in kept}
    for a, b in itertools.combinations(list(phi), 2):
        diff = (a[0] != b[0], a[1] != b[1], a[2] != b[2])
        if sum(diff) != 1:
            continue
        axis = ("model", "yontem", "tohum")[diff.index(True)]
        row = dict(dataset=name, axis=axis, a=str(a), b=str(b), tau_b=P.tau_b(phi[a], phi[b]))
        for k in P.K_LIST:
            row[f"J{k}_adj"] = P.adj_jaccard(phi[a], phi[b], min(k, d // 2), nulls[k])
        rows.append(row)
    res = pd.DataFrame(rows)

    by_seed = {s: [phi[(m, e, s)] for m in kept for e in methods] for s in range(n_seeds)}
    lam, t_half, (h1, h2) = P.choose_lambda(by_seed)
    summary = dict(dataset=name, rashomon=",".join(kept), eps=eps, lam=lam,
                   consensus_halfsplit_tau=t_half)
    base = []
    for m in kept:
        for e in methods:
            a = np.mean([phi[(m, e, s)] for s in range(0, n_seeds, 2)], axis=0)
            b = np.mean([phi[(m, e, s)] for s in range(1, n_seeds, 2)], axis=0)
            base.append(P.tau_b(a, b))
    summary["single_halfsplit_tau_mean"] = float(np.nanmean(base)) if base else np.nan
    res.to_csv(out, index=False)
    pd.DataFrame([summary]).to_csv(out.replace(".csv", "_ozet.csv"), index=False)
    # --- end of the part identical to P.run() ---

    # additional: split-half stability (tau_b and J5adj) and deletion fidelity
    seeds = list(range(n_seeds)); ev, od = seeds[::2], seeds[1::2]
    kmax = min(10, d)
    cons_rows = []

    def add(label, r1, r2, r_all):
        order = list(np.argsort(-r_all))
        fid = np.mean([deletion_auc(pipes0[m], Xte, yte, order, kmax) for m in kept])
        cons_rows.append(dict(dataset=name, ranking=label, halfsplit_tau=P.tau_b(r1, r2),
                              halfsplit_J5adj=jadj5(r1, r2, d, nulls[5]), deletion_auc=fid))

    single = []
    for m in kept:
        for e in methods:
            r1 = np.mean([phi[(m, e, s)] for s in ev], axis=0)
            r2 = np.mean([phi[(m, e, s)] for s in od], axis=0)
            ra = np.mean([phi[(m, e, s)] for s in seeds], axis=0)
            add(f"single:{m}:{e}", r1, r2, ra)
    allphi = [p for s in seeds for p in by_seed[s]]
    add("borda", borda(h1), borda(h2), borda(allphi))
    for l in P.LAMBDAS:
        add(f"consensus:{l}", P.consensus(h1, l), P.consensus(h2, l), P.consensus(allphi, l))
    cons = pd.DataFrame(cons_rows); cons["selected_lambda"] = lam
    cons.to_csv(out.replace(".csv", "_cons.csv"), index=False)

    ph = pd.DataFrame([dict(dataset=name, model=k[0], method=k[1], seed=k[2],
                            in_set=k[0] in kept,
                            **{c: v for c, v in zip(X.columns, phi_all[k])}) for k in phi_all])
    ph.to_csv(out.replace(".csv", "_phi.csv"), index=False)
    perf.to_csv(out.replace(".csv", "_perf.csv"), index=False)
    pd.DataFrame({m: scores[m] for m in models}).assign(dataset=name).to_csv(
        out.replace(".csv", "_folds.csv"), index=False)
    desc["seconds"] = time.time() - t0
    pd.DataFrame([desc]).to_csv(out.replace(".csv", "_desc.csv"), index=False)
    print(res.groupby("axis")[["tau_b", "J5_adj"]].mean(), "\n", summary,
          f"\n done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=int, required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", default="lr,rf,xgb,mlp")
    ap.add_argument("--methods", default="shap,lime,perm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--explain-extra", default=None, help="families outside the set that are explained as well")
    a = ap.parse_args()
    run(a.dataset, a.name or f"openml_{a.dataset}", a.seeds, a.models.split(","),
        a.methods.split(","), a.out, a.explain_extra.split(",") if a.explain_extra else None)
