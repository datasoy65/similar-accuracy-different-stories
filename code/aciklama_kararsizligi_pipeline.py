"""
Similar Accuracy, Different Stories: experiment pipeline, version 1
(the protocol of the Materials and methods section of the article).
The file name means "explanation instability pipeline".

Usage:
    python aciklama_kararsizligi_pipeline.py --dataset 31 --seeds 5 --out result_31.csv

--dataset : OpenML dataset identifier (e.g. 31 = credit-g). Needs access to OpenML.

Version 1 is kept because versions 2 and 3 import its model, metric and consensus
functions. Its own explain() and run() are superseded by version 2 (see
aciklama_kararsizligi_pipeline_v2.py) and are not used for the reported results.
"""
import argparse
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

K_LIST = (3, 5, 10)
N_EXPLAIN = 500          # maximum number of held-out instances used for explanation
LAMBDAS = (0.0, 0.5, 1.0, 2.0)


# ----------------------------------------------------------------- data / models
def load_openml(did):
    import openml
    ds = openml.datasets.get_dataset(did)
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
    return X, pd.Series(y).astype("category").cat.codes.values


def make_preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])


def make_model(name, seed):
    if name == "lr":
        return LogisticRegression(max_iter=2000, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=seed)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                             random_state=seed, n_jobs=-1, verbosity=0)
    raise ValueError(name)


def build(name, X, seed):
    return Pipeline([("pre", make_preprocessor(X)), ("clf", make_model(name, seed))])


# ----------------------------------------------- near-equivalent set
def rashomon_set(models, X, y, seed0=0, eps_floor=0.01):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed0)
    scores = {m: cross_val_score(build(m, X, seed0), X, y, cv=cv,
                                 scoring="balanced_accuracy") for m in models}
    means = {m: s.mean() for m, s in scores.items()}
    best = max(means, key=means.get)
    se_best = scores[best].std(ddof=1) / np.sqrt(len(scores[best]))
    eps = max(eps_floor, se_best)
    kept = [m for m in models if means[best] - means[m] <= eps]
    return kept, means, eps


# ----------------------------------------------------- global importance
def _group_to_original(values, feat_names, orig_cols):
    """Sum one-hot columns into their source feature (after the absolute value).
    Version 1 matched columns by name prefix; this was corrected in version 2."""
    out = np.zeros(len(orig_cols))
    for fn, v in zip(feat_names, values):
        base = fn.split("__", 1)[1]
        for i, oc in enumerate(orig_cols):
            if base == oc or base.startswith(oc + "_"):
                out[i] += v
                break
    return out


def explain(method, pipe, Xte, yte, seed):
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    orig_cols = list(Xte.columns)
    if method == "perm":
        r = permutation_importance(pipe, Xte, yte, scoring="balanced_accuracy",
                                   n_repeats=10, random_state=seed)
        imp = r.importances_mean                       # already at the level of source features
    else:
        Z = pre.transform(Xte)
        names = pre.get_feature_names_out()
        rng = np.random.RandomState(seed)
        if method == "shap":
            import shap
            bg = shap.sample(Z, min(100, len(Z)), random_state=seed)
            f = lambda a: clf.predict_proba(a)
            if hasattr(clf, "feature_importances_"):
                sv = shap.TreeExplainer(clf).shap_values(Z)
            else:
                sv = shap.KernelExplainer(f, bg).shap_values(Z[:100], nsamples=200)
            sv = np.array(sv)
            if sv.ndim == 3:                           # (class, instance, feature) or the reverse
                sv = np.abs(sv).mean(axis=0 if sv.shape[0] == len(clf.classes_) else -1)
            vals = np.abs(sv).mean(axis=0)
        elif method == "lime":
            from lime.lime_tabular import LimeTabularExplainer
            ex = LimeTabularExplainer(Z, mode="classification", random_state=seed,
                                      discretize_continuous=False)
            idx = rng.choice(len(Z), min(100, len(Z)), replace=False)
            vals = np.zeros(Z.shape[1])
            for i in idx:
                e = ex.explain_instance(Z[i], clf.predict_proba, num_features=Z.shape[1],
                                        num_samples=1000)
                for j, w in e.as_map()[e.available_labels()[0]]:
                    vals[j] += abs(w)
            vals /= len(idx)
        imp = _group_to_original(vals, names, orig_cols)
    imp = np.asarray(imp, dtype=float)
    return imp / imp.sum() if imp.sum() != 0 else imp


# --------------------------------------------------------- agreement measures
def topk(v, k):
    return set(np.argsort(-v)[:k])


def jaccard(a, b, k):
    ta, tb = topk(a, k), topk(b, k)
    return len(ta & tb) / len(ta | tb)


def jaccard_null(d, k, n_sim=10000, seed=0):
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_sim):
        a, b = set(rng.choice(d, k, replace=False)), set(rng.choice(d, k, replace=False))
        vals.append(len(a & b) / len(a | b))
    return float(np.mean(vals))


def adj_jaccard(a, b, k, null):
    j = jaccard(a, b, k)
    return (j - null) / (1 - null) if null < 1 else np.nan


def tau_b(a, b):
    return kendalltau(a, b, variant="b").statistic


# ------------------------------------------------------- consensus ranking
def consensus(phis, lam):
    P = np.vstack(phis)
    return P.mean(axis=0) - lam * P.std(axis=0)


def choose_lambda(by_seed):
    """by_seed: {seed: [phi,...]}. Split the seeds into two halves and choose the lambda
    that maximises tau_b between the consensus rankings of the two halves."""
    seeds = sorted(by_seed)
    h1 = [p for s in seeds[::2] for p in by_seed[s]]
    h2 = [p for s in seeds[1::2] for p in by_seed[s]]
    best, best_tau = 0.0, -np.inf
    for lam in LAMBDAS:
        t = tau_b(consensus(h1, lam), consensus(h2, lam))
        if t > best_tau:
            best, best_tau = lam, t
    return best, best_tau, (h1, h2)


# ------------------------------------------------------------------- main flow
def run(X, y, dataset_name, n_seeds, models, methods, out):
    d = X.shape[1]
    kept, means, eps = rashomon_set(models, X, y)
    print(f"[{dataset_name}] mean BA: {means} | eps={eps:.4f} | set: {kept}")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    if len(Xte) > N_EXPLAIN:
        Xte, _, yte, _ = train_test_split(Xte, yte, train_size=N_EXPLAIN, stratify=yte, random_state=0)

    phi = {}
    for m in kept:
        for s in range(n_seeds):
            pipe = build(m, Xtr, s).fit(Xtr, ytr)
            for e in methods:
                phi[(m, e, s)] = explain(e, pipe, Xte, yte, s)

    rows = []
    nulls = {k: jaccard_null(d, min(k, d // 2)) for k in K_LIST}
    keys = list(phi)
    for a, b in itertools.combinations(keys, 2):
        (ma, ea, sa), (mb, eb, sb) = a, b
        # find the axis: pairs that differ in exactly one component
        diff = (ma != mb, ea != eb, sa != sb)
        if sum(diff) != 1:
            continue
        axis = ("model", "yontem", "tohum")[diff.index(True)]
        row = dict(dataset=dataset_name, axis=axis, a=str(a), b=str(b),
                   tau_b=tau_b(phi[a], phi[b]))
        for k in K_LIST:
            kk = min(k, d // 2)
            row[f"J{k}_adj"] = adj_jaccard(phi[a], phi[b], kk, nulls[k])
        rows.append(row)
    res = pd.DataFrame(rows)

    # consensus: stability between the two seed halves
    by_seed = {s: [phi[(m, e, s)] for m in kept for e in methods] for s in range(n_seeds)}
    lam, t_half, (h1, h2) = choose_lambda(by_seed) if n_seeds >= 2 else (0, np.nan, ([], []))
    summary = dict(dataset=dataset_name, rashomon=",".join(kept), eps=eps, lam=lam,
                   consensus_halfsplit_tau=t_half)
    # single model-method baseline: mean tau_b between seed halves for the same (m, e)
    base = []
    for m in kept:
        for e in methods:
            a = np.mean([phi[(m, e, s)] for s in range(0, n_seeds, 2)], axis=0)
            b = np.mean([phi[(m, e, s)] for s in range(1, n_seeds, 2)], axis=0)
            base.append(tau_b(a, b))
    summary["single_halfsplit_tau_mean"] = float(np.nanmean(base)) if base else np.nan
    res.to_csv(out, index=False)
    pd.DataFrame([summary]).to_csv(out.replace(".csv", "_ozet.csv"), index=False)
    print(res.groupby("axis")[["tau_b"] + [f"J{k}_adj" for k in K_LIST]].mean())
    print(summary)
    return res, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=int, required=True, help="OpenML dataset identifier")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", default="lr,rf,xgb,mlp")
    ap.add_argument("--methods", default="shap,lime,perm")
    ap.add_argument("--out", default="result.csv")
    a = ap.parse_args()
    X, y = load_openml(a.dataset)
    run(X, y, f"openml_{a.dataset}", a.seeds, a.models.split(","), a.methods.split(","), a.out)
