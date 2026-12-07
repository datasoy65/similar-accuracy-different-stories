"""Raw (unnormalised) permutation importances of the main analysis.
Recomputes permutation importance with the same seeds (same split, same held-out
sample, same random_state), stores the raw vector and its sum, and compares it with
the stored normalised vector. rebuild_v3.py uses these raw values for the version-3
normalisation. Output: out_check/<name>_permraw.csv"""
import argparse
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
import aciklama_kararsizligi_pipeline_v2 as P

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", type=int); ap.add_argument("--name")
a = ap.parse_args()
X, y = P.load_openml(a.dataset)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
if len(Xte) > P.N_EXPLAIN:
    Xte, _, yte, _ = train_test_split(Xte, yte, train_size=P.N_EXPLAIN, stratify=yte, random_state=0)
ph = pd.read_csv(f"out2/{a.name}_phi.csv"); cols = list(X.columns)
rows = []
for m in [m for m in ["lr", "rf", "xgb", "mlp"] if m in set(ph.model)]:
    for s in range(5):
        pipe = P.build(m, Xtr, s).fit(Xtr, ytr)
        r = permutation_importance(pipe, Xte, yte, scoring="balanced_accuracy", n_repeats=10, random_state=s).importances_mean
        S = float(r.sum())
        stored = ph[(ph.model == m) & (ph.method == "perm") & (ph.seed == s)][cols].values[0].astype(float)
        renorm = r / S if S != 0 else r
        rows.append(dict(dataset=a.name, model=m, seed=s, in_set=bool(ph[ph.model == m].in_set.iloc[0]),
                         raw_sum=S, raw_abs_sum=float(np.abs(r).sum()), n_neg=int((r < 0).sum()), n_zero=int((r == 0).sum()),
                         d=len(cols), max_abs_diff=float(np.max(np.abs(renorm - stored))),
                         **{f"raw__{c}": v for c, v in zip(cols, r)}))
    print(a.name, m, flush=True)
pd.DataFrame(rows).to_csv(f"out_check/{a.name}_permraw.csv", index=False)
