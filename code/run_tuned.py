"""Sensitivity analysis with tuned models (outputs in out_tuned/).
For every family, random search on the training part (30 configurations, inner stratified
3-fold CV, balanced accuracy) over the search ranges of the hyperparameter table of the
article. run_ext2.run() is then run unchanged, except that the models are built with the
best configuration found."""
import argparse, json, time
import numpy as np
from scipy.stats import loguniform, uniform, randint
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
import aciklama_kararsizligi_pipeline as V1
import aciklama_kararsizligi_pipeline_v2 as P
import run_ext2

SPACES = {
    "lr": {"clf__C": loguniform(1e-3, 1e2)},
    "rf": {"clf__n_estimators": randint(200, 601), "clf__max_depth": [3, 5, 8, 12, 20, None],
           "clf__min_samples_leaf": randint(1, 21)},
    "xgb": {"clf__learning_rate": uniform(0.01, 0.29), "clf__max_depth": randint(2, 11),
            "clf__n_estimators": randint(100, 601), "clf__subsample": uniform(0.6, 0.4)},
    "mlp": {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": loguniform(1e-5, 1e-2),
            "clf__learning_rate_init": loguniform(1e-4, 1e-2)},
}
_orig_make_model = V1.make_model


def tune(models, Xtr, ytr, n_iter=30):
    best = {}
    for m in models:
        pipe = V1.build(m, Xtr, 0)
        rs = RandomizedSearchCV(pipe, SPACES[m], n_iter=n_iter, scoring="balanced_accuracy",
                                cv=StratifiedKFold(3, shuffle=True, random_state=0),
                                random_state=0, n_jobs=1, error_score=np.nan)
        rs.fit(Xtr, ytr)
        best[m] = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
                   for k, v in rs.best_params_.items()}
        print(f"  tuned {m}: {best[m]} inner BA={rs.best_score_:.4f}", flush=True)
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    models = ["lr", "rf", "xgb", "mlp"]
    X, y = P.load_openml(a.dataset)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    best = tune(models, Xtr, ytr)
    json.dump(best, open(a.out.replace(".csv", "_params.json"), "w"), indent=1, default=str)

    def make_tuned(name, seed):
        mdl = _orig_make_model(name, seed)
        p = dict(best[name])
        if "hidden_layer_sizes" in p:
            p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        mdl.set_params(**p)
        return mdl
    V1.make_model = make_tuned
    print(f"[{a.name}] tuning {time.time()-t0:.0f}s", flush=True)
    run_ext2.run(a.dataset, a.name, 5, models, ["shap", "lime", "perm"], a.out)
