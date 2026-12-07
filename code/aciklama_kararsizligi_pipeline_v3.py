"""
Similar Accuracy, Different Stories: experiment pipeline, version 3 (used for all
reported results).

Changes with respect to version 2:
  1. Normalisation: phi / sum(|phi|). The phi / sum(phi) of version 2 reversed the
     ranking of a permutation-importance vector whose raw sum was negative. SHAP and
     LIME importances are non-negative, so their results do not change.
  2. The chance level E0(d, k) uses the exact hypergeometric formula instead of
     Monte Carlo simulation.
  3. The global NumPy generator used by KernelSHAP is seeded (it was not in version 2).
  4. explain_ctrl(): the choice of explained instances (inst_seed) and the explainer's
     own randomness (expl_seed) can be controlled separately (control experiment of
     the article).
"""
from math import comb
import numpy as np
from sklearn.inspection import permutation_importance

import aciklama_kararsizligi_pipeline_v2 as V2
from aciklama_kararsizligi_pipeline_v2 import (build, load_openml, rashomon_set, group_matrix, _to_nc,
                                               tau_b, consensus, choose_lambda, K_LIST, N_EXPLAIN, LAMBDAS,
                                               N_LOCAL, N_BG, N_LIME_TRAIN)
from aciklama_kararsizligi_pipeline import topk


def jaccard_null(d, k, **_):
    return sum(comb(k, i) * comb(d - k, k - i) / comb(d, k) * i / (2 * k - i)
               for i in range(max(0, 2 * k - d), k + 1))


def jaccard(a, b, k):
    ta, tb = topk(a, k), topk(b, k)
    return len(ta & tb) / len(ta | tb)


def adj_jaccard(a, b, k, null):
    return (jaccard(a, b, k) - null) / (1 - null) if null < 1 else np.nan


def normalise(imp):
    imp = np.asarray(imp, dtype=float)
    s = np.abs(imp).sum()
    return imp / s if s > 0 else imp


def explain_ctrl(method, pipe, Xtr, Xte, yte, inst_seed, expl_seed):
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    orig_cols = list(Xte.columns)
    if method == "perm":
        r = permutation_importance(pipe, Xte, yte, scoring="balanced_accuracy", n_repeats=10, random_state=expl_seed)
        return normalise(r.importances_mean)
    G = group_matrix(pre, orig_cols)
    Z = pre.transform(Xte)
    idx = np.random.RandomState(inst_seed).choice(len(Z), min(N_LOCAL, len(Z)), replace=False)
    Zs = Z[idx]; C = len(clf.classes_)
    rng = np.random.RandomState(expl_seed + 10_000)
    if method == "shap":
        import shap
        if hasattr(clf, "feature_importances_"):
            sv = shap.TreeExplainer(clf).shap_values(Zs)
        else:
            Ztr = pre.transform(Xtr.iloc[rng.choice(len(Xtr), min(N_BG, len(Xtr)), replace=False)])
            np.random.seed(expl_seed)
            sv = shap.KernelExplainer(clf.predict_proba, Ztr).shap_values(Zs, nsamples=200, silent=True)
        S = _to_nc(sv, len(Zs), Z.shape[1], C)
    else:
        from lime.lime_tabular import LimeTabularExplainer
        Ztr = pre.transform(Xtr.iloc[rng.choice(len(Xtr), min(N_LIME_TRAIN, len(Xtr)), replace=False)])
        ex = LimeTabularExplainer(Ztr, mode="classification", random_state=expl_seed, discretize_continuous=False)
        mu, sd = ex.scaler.mean_, ex.scaler.scale_
        S = np.zeros((len(Zs), Z.shape[1], C))
        for i, z in enumerate(Zs):
            e = ex.explain_instance(z, clf.predict_proba, labels=list(range(C)), num_features=Z.shape[1], num_samples=1000)
            for c in range(C):
                for j, w in e.as_map()[c]:
                    S[i, j, c] = w * (z[j] - mu[j]) / sd[j]
    grouped = np.einsum("npc,pk->nkc", S, G)
    return normalise(np.abs(grouped).mean(axis=(0, 2)))
