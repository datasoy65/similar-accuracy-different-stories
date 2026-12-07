"""Control analysis of the SHAP configuration (sensitivity analysis (viii) of the article).
(a) On binary datasets, TreeSHAP for XGBoost in the near-equivalent set with two settings:
    the main analysis (model_output='raw' = log-odds, feature_perturbation='tree_path_dependent')
    and a common setting (model_output='probability', 'interventional', background of 100
    training instances), seeds 0..4; the same comparison for RF at seed 0.
(b) Convergence of KernelSHAP: 200 and 1000 coalition samples at seed 0 for LR and MLP in
    the near-equivalent set.
The explained instances are those of the main analysis (RandomState(seed).choice).
Output: out_check/<name>_shapctrl.csv"""
import argparse
import numpy as np, pandas as pd, shap
from sklearn.model_selection import train_test_split
import aciklama_kararsizligi_pipeline_v3 as P

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", type=int); ap.add_argument("--name")
a = ap.parse_args()
X, y = P.load_openml(a.dataset)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
if len(Xte) > P.N_EXPLAIN:
    Xte, _, yte, _ = train_test_split(Xte, yte, train_size=P.N_EXPLAIN, stratify=yte, random_state=0)
kept = pd.read_csv(f"out2/{a.name}_ozet.csv").rashomon.iloc[0].split(",")
binary = len(np.unique(y)) == 2
rows = []


def vec(S, G):
    return P.normalise(np.abs(np.einsum("npc,pk->nkc", S, G)).mean(axis=(0, 2)))


for m in kept:
    for s in range(5):
        if m == "rf" and s > 0: break
        if m in ("lr", "mlp") and s > 0: break
        if m in ("xgb", "rf") and not binary: break
        pipe = P.build(m, Xtr, s).fit(Xtr, ytr)
        pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
        G = P.group_matrix(pre, list(X.columns)); Z = pre.transform(Xte)
        idx = np.random.RandomState(s).choice(len(Z), min(P.N_LOCAL, len(Z)), replace=False); Zs = Z[idx]
        C = len(clf.classes_)
        if m in ("xgb", "rf"):
            S0 = P._to_nc(shap.TreeExplainer(clf).shap_values(Zs), len(Zs), Z.shape[1], C)
            bg = pre.transform(Xtr.iloc[np.random.RandomState(s + 10_000).choice(len(Xtr), min(100, len(Xtr)), replace=False)])
            te = shap.TreeExplainer(clf, data=bg, model_output="probability", feature_perturbation="interventional")
            S1 = P._to_nc(te.shap_values(Zs), len(Zs), Z.shape[1], C)
            for cfg, S in [("raw_pathdep", S0), ("prob_interv", S1)]:
                rows.append(dict(dataset=a.name, model=m, seed=s, cfg=cfg, **dict(zip(X.columns, vec(S, G)))))
        else:
            bg = pre.transform(Xtr.iloc[np.random.RandomState(10_000).choice(len(Xtr), min(100, len(Xtr)), replace=False)])
            for ns in (200, 1000):
                np.random.seed(0)
                S = P._to_nc(shap.KernelExplainer(clf.predict_proba, bg).shap_values(Zs, nsamples=ns, silent=True), len(Zs), Z.shape[1], C)
                rows.append(dict(dataset=a.name, model=m, seed=s, cfg=f"kernel_{ns}", **dict(zip(X.columns, vec(S, G)))))
    print(a.name, m, flush=True)
pd.DataFrame(rows).to_csv(f"out_check/{a.name}_shapctrl.csv", index=False)
