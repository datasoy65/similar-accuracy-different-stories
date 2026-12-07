"""Further raw permutation importances:
  --mode tuned : tuned models (out_tuned/<name>_params.json), whole held-out sample (at most 500)
  --mode n100  : main models in the near-equivalent set, on the same 100 instances that
                 SHAP and LIME explain (sensitivity analysis (iii) of the article)
The raw vector and its sum are stored; the normalisation is applied later."""
import argparse, json
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
import aciklama_kararsizligi_pipeline as V1
import aciklama_kararsizligi_pipeline_v2 as P

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", type=int); ap.add_argument("--name"); ap.add_argument("--mode")
a = ap.parse_args()
X, y = P.load_openml(a.dataset)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
if len(Xte) > P.N_EXPLAIN:
    Xte, _, yte, _ = train_test_split(Xte, yte, train_size=P.N_EXPLAIN, stratify=yte, random_state=0)
cols = list(X.columns)
if a.mode == "tuned":
    best = json.load(open(f"out_tuned/{a.name}_params.json"))
    _orig = V1.make_model
    def make_tuned(name, seed):
        mdl = _orig(name, seed); p = dict(best[name])
        if "hidden_layer_sizes" in p: p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        mdl.set_params(**p); return mdl
    V1.make_model = make_tuned
    models = sorted(set(pd.read_csv(f"out_tuned/{a.name}_phi.csv").model))
else:
    models = pd.read_csv(f"out2/{a.name}_ozet.csv").rashomon.iloc[0].split(",")
rows = []
for m in models:
    for s in range(5):
        pipe = P.build(m, Xtr, s).fit(Xtr, ytr)
        if a.mode == "n100":
            idx = np.random.RandomState(s).choice(len(Xte), min(P.N_LOCAL, len(Xte)), replace=False)
            Xe, ye = Xte.iloc[idx], yte[idx]
        else:
            Xe, ye = Xte, yte
        r = permutation_importance(pipe, Xe, ye, scoring="balanced_accuracy", n_repeats=10, random_state=s).importances_mean
        rows.append(dict(dataset=a.name, model=m, seed=s, raw_sum=float(r.sum()), **{f"raw__{c}": v for c, v in zip(cols, r)}))
    print(a.name, m, flush=True)
pd.DataFrame(rows).to_csv(f"out_check/{a.name}_permraw_{a.mode}.csv", index=False)
