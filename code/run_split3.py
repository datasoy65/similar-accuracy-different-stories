"""Repeated splits (sensitivity analysis (vii) of the article). run_ext2.run() runs
unchanged except that the training/held-out split uses random_state=--split and the
explanation and agreement functions come from version 3 (normalisation by sum |phi|,
exact E0, seeded KernelSHAP)."""
import argparse
import numpy as np
from sklearn.model_selection import train_test_split as _tts
import aciklama_kararsizligi_pipeline_v2 as V2
import aciklama_kararsizligi_pipeline_v3 as V3
import run_ext2

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", type=int, required=True); ap.add_argument("--name", required=True)
ap.add_argument("--split", type=int, required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()


def tts(*arrays, **kw):
    kw["random_state"] = a.split
    return _tts(*arrays, **kw)


def explain_v3(method, pipe, Xtr, Xte, yte, seed):
    # as in the main analysis: one seed sets both the explained instances and the explainer
    return V3.explain_ctrl(method, pipe, Xtr, Xte, yte, inst_seed=seed, expl_seed=seed)


run_ext2.train_test_split = tts
run_ext2.P.explain = explain_v3
run_ext2.P.jaccard_null = V3.jaccard_null
run_ext2.P.adj_jaccard = V3.adj_jaccard
run_ext2.run(a.dataset, a.name, 5, ["lr", "rf", "xgb", "mlp"], ["shap", "lime", "perm"], a.out)
