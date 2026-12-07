"""Local fit of the LIME surrogate (e.score, weighted R^2; sensitivity analysis (viii)).
Same configuration as the main analysis (aciklama_kararsizligi_pipeline_v2.explain,
seed 0), for the models in the near-equivalent set; the score is stored for every
explained instance and class. Output: out_check/<name>_limefit.csv"""
import argparse
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
import aciklama_kararsizligi_pipeline_v2 as P

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", type=int); ap.add_argument("--name")
a = ap.parse_args()
X, y = P.load_openml(a.dataset)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
if len(Xte) > P.N_EXPLAIN:
    Xte, _, yte, _ = train_test_split(Xte, yte, train_size=P.N_EXPLAIN, stratify=yte, random_state=0)
kept = pd.read_csv(f"out2/{a.name}_ozet.csv").rashomon.iloc[0].split(",")
from lime.lime_tabular import LimeTabularExplainer
rows = []
s = 0
for m in kept:
    pipe = P.build(m, Xtr, s).fit(Xtr, ytr)
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    rng = np.random.RandomState(s)
    Z = pre.transform(Xte)
    idx = rng.choice(len(Z), min(P.N_LOCAL, len(Z)), replace=False)
    Ztr = pre.transform(Xtr.iloc[rng.choice(len(Xtr), min(P.N_LIME_TRAIN, len(Xtr)), replace=False)])
    ex = LimeTabularExplainer(Ztr, mode="classification", random_state=s, discretize_continuous=False)
    labels = list(range(len(clf.classes_)))
    captured = []
    _orig = ex.base.explain_instance_with_data
    def _wrap(*args, **kw):
        out = _orig(*args, **kw); captured.append(float(out[2])); return out
    ex.base.explain_instance_with_data = _wrap
    for i in idx:
        captured.clear()
        ex.explain_instance(Z[i], clf.predict_proba, labels=labels, num_features=Z.shape[1], num_samples=1000)
        for c, sc in zip(labels, captured):
            rows.append(dict(dataset=a.name, model=m, instance=int(i), label=c, score=sc, n_classes=len(labels), p=Z.shape[1]))
    print(a.name, m, flush=True)
pd.DataFrame(rows).to_csv(f"out_check/{a.name}_limefit.csv", index=False)
