"""COMPAS with conceptual feature groups (case study of the article). The binary
indicators of OpenML 42192 are merged into single categorical variables:
race_African-American/race_Caucasian -> race (African-American / Caucasian / other),
age_cat_* -> age_cat, c_charge_degree_F/M -> c_charge_degree.
SHAP/LIME contributions are then summed within each group, and permutation importance
shuffles the group together. The main pipeline (run_ext2.run) runs with the version-3
explanation and agreement functions and split 0."""
import numpy as np, pandas as pd
import aciklama_kararsizligi_pipeline_v2 as V2
import aciklama_kararsizligi_pipeline_v3 as V3
import run_ext2


def load_grouped(did):
    X, y = V2.load_openml(did)
    X = X.copy()
    def pick(prefix, labels, other):
        cols = [c for c in X.columns if c.startswith(prefix)]
        lab = pd.Series(other, index=X.index, dtype=object)
        for c in cols:
            lab[X[c].astype(float) == 1] = labels.get(c, c[len(prefix):])
        return lab.astype("category"), cols
    race, rc = pick("race_", {}, "other")
    agec, ac = pick("age_cat_", {}, "unknown")
    chg, cc = pick("c_charge_degree_", {}, "other")
    X = X.drop(columns=rc + ac + cc)
    X["race"], X["age_cat"], X["c_charge_degree"] = race, agec, chg
    return X, y


def explain_v3(method, pipe, Xtr, Xte, yte, seed):
    return V3.explain_ctrl(method, pipe, Xtr, Xte, yte, inst_seed=seed, expl_seed=seed)


run_ext2.load = load_grouped
run_ext2.P.explain = explain_v3
run_ext2.P.jaccard_null = V3.jaccard_null
run_ext2.P.adj_jaccard = V3.adj_jaccard
run_ext2.run(42192, "compas_grouped", 5, ["lr", "rf", "xgb", "mlp"], ["shap", "lime", "perm"], "out_check/compas_grouped.csv")
