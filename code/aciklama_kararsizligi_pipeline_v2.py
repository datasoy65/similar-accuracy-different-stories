"""
Similar Accuracy, Different Stories: experiment pipeline, version 2.

Changes with respect to version 1 (aciklama_kararsizligi_pipeline.py):
  1. One-hot mapping error corrected: columns are now mapped from the structure of the
     ColumnTransformer, not by name prefix. In version 1 a column such as "age" also
     received the importance of columns whose names began with "age_", e.g. "age_cat_25-45".
  2. SHAP and LIME use the same sample: the same 100 held-out instances drawn with the
     seed (tree SHAP, kernel SHAP and LIME). Permutation importance needs labels and
     uses the whole held-out sample (at most 500 instances).
  3. Grouping: the signed contributions of the one-hot columns of a feature are summed
     within each instance before the absolute value is taken (for SHAP this is the
     contribution of the source feature by additivity). For LIME the contribution of
     column j is w_j * (z_ij - mu_j) / s_j (the local linear contribution in LIME's own
     scaler).
  4. In multiclass problems SHAP and LIME average over all classes.
  5. The SHAP background and the LIME training statistics come from the training part.
  6. The near-equivalent set is formed by cross-validation on the training part only
     (held-out instances are never used).
The agreement measures (Jaccard, tau_b, consensus) are unchanged and taken from version 1.
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

import aciklama_kararsizligi_pipeline as V1
from aciklama_kararsizligi_pipeline import (build, load_openml, topk, jaccard, jaccard_null,
                                            adj_jaccard, tau_b, consensus, choose_lambda,
                                            K_LIST, N_EXPLAIN, LAMBDAS)

N_LOCAL = 100      # number of instances explained by SHAP/LIME
N_BG = 100         # SHAP background size
N_LIME_TRAIN = 1000


def rashomon_set(models, Xtr, ytr, seed0=0, eps_floor=0.01):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed0)
    scores = {m: cross_val_score(build(m, Xtr, seed0), Xtr, ytr, cv=cv,
                                 scoring="balanced_accuracy") for m in models}
    means = {m: s.mean() for m, s in scores.items()}
    best = max(means, key=means.get)
    se_best = scores[best].std(ddof=1) / np.sqrt(len(scores[best]))
    eps = max(eps_floor, se_best)
    kept = [m for m in models if means[best] - means[m] <= eps]
    return kept, means, eps, scores, best


def group_matrix(pre, orig_cols):
    """G[j, i] = 1 if transformed column j belongs to source feature i (from the structure)."""
    p = len(pre.get_feature_names_out())
    G = np.zeros((p, len(orig_cols)))
    pos = 0
    for name, trans, cols in pre.transformers_:
        if name == "remainder" or trans == "drop" or len(cols) == 0:
            continue
        if name == "num":
            for c in cols:
                G[pos, orig_cols.index(c)] = 1; pos += 1
        elif name == "cat":
            oh = trans.named_steps["oh"]
            for c, cats in zip(cols, oh.categories_):
                for _ in cats:
                    G[pos, orig_cols.index(c)] = 1; pos += 1
    assert pos == p, (pos, p)
    return G


def _to_nc(sv, n, p, C):
    """Bring SHAP output to the shape (instance, column, class output)."""
    if isinstance(sv, list):
        return np.stack([np.asarray(s) for s in sv], axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:
        return sv[:, :, None]
    if sv.shape[0] == n and sv.shape[1] == p:
        return sv
    if sv.shape[0] == C:
        return np.moveaxis(sv, 0, -1)
    raise ValueError(sv.shape)


def explain(method, pipe, Xtr, Xte, yte, seed):
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    orig_cols = list(Xte.columns)
    rng = np.random.RandomState(seed)
    if method == "perm":
        r = permutation_importance(pipe, Xte, yte, scoring="balanced_accuracy",
                                   n_repeats=10, random_state=seed)
        imp = r.importances_mean
    else:
        G = group_matrix(pre, orig_cols)
        Z = pre.transform(Xte)
        idx = rng.choice(len(Z), min(N_LOCAL, len(Z)), replace=False)
        Zs = Z[idx]
        C = len(clf.classes_)
        if method == "shap":
            import shap
            if hasattr(clf, "feature_importances_"):
                sv = shap.TreeExplainer(clf).shap_values(Zs)
            else:
                Ztr = pre.transform(Xtr.iloc[rng.choice(len(Xtr), min(N_BG, len(Xtr)), replace=False)])
                sv = shap.KernelExplainer(clf.predict_proba, Ztr).shap_values(Zs, nsamples=200, silent=True)
            S = _to_nc(sv, len(Zs), Z.shape[1], C)                    # (n, p, c)
        elif method == "lime":
            from lime.lime_tabular import LimeTabularExplainer
            Ztr = pre.transform(Xtr.iloc[rng.choice(len(Xtr), min(N_LIME_TRAIN, len(Xtr)), replace=False)])
            ex = LimeTabularExplainer(Ztr, mode="classification", random_state=seed,
                                      discretize_continuous=False)
            mu, sd = ex.scaler.mean_, ex.scaler.scale_
            labels = list(range(C))
            S = np.zeros((len(Zs), Z.shape[1], C))
            for i, z in enumerate(Zs):
                e = ex.explain_instance(z, clf.predict_proba, labels=labels,
                                        num_features=Z.shape[1], num_samples=1000)
                for c in labels:
                    for j, w in e.as_map()[c]:
                        S[i, j, c] = w * (z[j] - mu[j]) / sd[j]
        grouped = np.einsum("npc,pk->nkc", S, G)                      # signed sum within each feature group
        imp = np.abs(grouped).mean(axis=(0, 2))
    imp = np.asarray(imp, dtype=float)
    return imp / imp.sum() if imp.sum() != 0 else imp
