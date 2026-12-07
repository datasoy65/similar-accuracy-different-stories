"""Control experiment that separates the sources of seed variation (sensitivity
analysis (vi) of the article). For each model in the near-equivalent set, only one
source of randomness changes at a time:
  train : training seed 0..2 (explained instances and explainer seed fixed at 0), RF and MLP
          only (LR and XGBoost without subsampling are deterministic given the data)
  expl  : explainer seed 0..2 (model seed 0, explained instances fixed)
  inst  : choice of the 100 explained instances 0..2 (model seed 0, explainer seed fixed),
          SHAP and LIME only
Output: out_seedctrl/<name>.csv (one importance vector per row)."""
import argparse
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
import aciklama_kararsizligi_pipeline_v3 as P

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", type=int); ap.add_argument("--name")
a = ap.parse_args()
X, y = P.load_openml(a.dataset)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
if len(Xte) > P.N_EXPLAIN:
    Xte, _, yte, _ = train_test_split(Xte, yte, train_size=P.N_EXPLAIN, stratify=yte, random_state=0)
kept = pd.read_csv(f"out2/{a.name}_ozet.csv").rashomon.iloc[0].split(",")
rows = []
def add(m, e, src, s, v):
    rows.append(dict(dataset=a.name, model=m, method=e, source=src, rep=s, **dict(zip(X.columns, v))))
for m in kept:
    base = P.build(m, Xtr, 0).fit(Xtr, ytr)
    for e in ["shap", "lime", "perm"]:
        for s in range(3):
            add(m, e, "expl", s, P.explain_ctrl(e, base, Xtr, Xte, yte, inst_seed=0, expl_seed=s))
            if e != "perm":
                add(m, e, "inst", s, P.explain_ctrl(e, base, Xtr, Xte, yte, inst_seed=s, expl_seed=0))
    if m in ("rf", "mlp"):
        for s in range(3):
            pipe = base if s == 0 else P.build(m, Xtr, s).fit(Xtr, ytr)
            for e in ["shap", "lime", "perm"]:
                add(m, e, "train", s, P.explain_ctrl(e, pipe, Xtr, Xte, yte, inst_seed=0, expl_seed=0))
    print(a.name, m, flush=True)
pd.DataFrame(rows).to_csv(f"out_seedctrl/{a.name}.csv", index=False)
