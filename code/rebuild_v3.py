"""Rebuilds the main (out2) and tuned (out_tuned) outputs with the version-3 rules.
- Permutation vectors are renormalised from the raw values (check_perm_raw*.py) as phi / sum(|phi|).
- SHAP and LIME vectors do not change (they are non-negative, so both normalisations agree).
- The pair table, summary, consensus and deletion fidelity are recomputed with the same code
  as run_ext2.run() and the exact E0.
Usage: python code/rebuild_v3.py --name <name> --src out2 --dst out3 [--tuned]"""
import argparse, itertools, json, shutil
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
import aciklama_kararsizligi_pipeline as V1
import aciklama_kararsizligi_pipeline_v3 as P
import run_ext2 as RX

ap = argparse.ArgumentParser()
ap.add_argument("--name"); ap.add_argument("--src"); ap.add_argument("--dst"); ap.add_argument("--tuned", action="store_true")
a = ap.parse_args()
n, src, dst = a.name, a.src, a.dst
desc = pd.read_csv(f"{src}/{n}_desc.csv"); did = int(desc.did.iloc[0])
ph = pd.read_csv(f"{src}/{n}_phi.csv")
cols = [c for c in ph.columns if c not in ("dataset", "model", "method", "seed", "in_set")]
raw = pd.read_csv(f"out_check/{n}_permraw_tuned.csv" if a.tuned else f"out_check/{n}_permraw.csv")
fixed = 0
for r in raw.to_dict("records"):
    v = np.array([r[f"raw__{c}"] for c in cols], dtype=float)
    mask = (ph.model == r["model"]) & (ph.method == "perm") & (ph.seed == r["seed"])
    assert mask.sum() == 1
    old = ph.loc[mask, cols].values[0].astype(float)
    ph.loc[mask, cols] = P.normalise(v)
    fixed += int(r["raw_sum"] < 0)
kept = pd.read_csv(f"{src}/{n}_ozet.csv").rashomon.iloc[0].split(",")
methods = ["shap", "lime", "perm"]; n_seeds = 5; d = len(cols)
phi_all = {(r.model, r.method, int(r.seed)): ph.loc[i, cols].values.astype(float) for i, r in ph.iterrows()}
phi = {k: v for k, v in phi_all.items() if k[0] in kept}

rows = []
nulls = {k: P.jaccard_null(d, min(k, d // 2)) for k in P.K_LIST}
for x, y in itertools.combinations(sorted(phi), 2):
    diff = (x[0] != y[0], x[1] != y[1], x[2] != y[2])
    if sum(diff) != 1: continue
    axis = ("model", "yontem", "tohum")[diff.index(True)]
    row = dict(dataset=n, axis=axis, a=str(x), b=str(y), tau_b=P.tau_b(phi[x], phi[y]))
    for k in P.K_LIST:
        row[f"J{k}_adj"] = P.adj_jaccard(phi[x], phi[y], min(k, d // 2), nulls[k])
    rows.append(row)
res = pd.DataFrame(rows)
by_seed = {s: [phi[(m, e, s)] for m in kept for e in methods] for s in range(n_seeds)}
lam, t_half, (h1, h2) = P.choose_lambda(by_seed)
oz = pd.read_csv(f"{src}/{n}_ozet.csv")
summary = dict(dataset=n, rashomon=",".join(kept), eps=float(oz.eps.iloc[0]), lam=lam, consensus_halfsplit_tau=t_half)
base = [P.tau_b(np.mean([phi[(m, e, s)] for s in range(0, 5, 2)], axis=0), np.mean([phi[(m, e, s)] for s in range(1, 5, 2)], axis=0))
        for m in kept for e in methods]
summary["single_halfsplit_tau_mean"] = float(np.nanmean(base))
summary["n_perm_negative_sum"] = fixed

# the seed-0 models are refitted for deletion fidelity (same split as the main pipeline)
if a.tuned:
    best = json.load(open(f"{src}/{n}_params.json")); _orig = V1.make_model
    def make_tuned(name, seed):
        mdl = _orig(name, seed); p = dict(best[name])
        if "hidden_layer_sizes" in p: p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        mdl.set_params(**p); return mdl
    V1.make_model = make_tuned
X, y = P.load_openml(did)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
if len(Xte) > P.N_EXPLAIN:
    Xte, _, yte, _ = train_test_split(Xte, yte, train_size=P.N_EXPLAIN, stratify=yte, random_state=0)
pipes0 = {m: P.build(m, Xtr, 0).fit(Xtr, ytr) for m in kept}
kmax = min(10, d); seeds = list(range(5)); ev, od = seeds[::2], seeds[1::2]
cons_rows = []
def add(label, r1, r2, r_all):
    order = list(np.argsort(-r_all))
    fid = np.mean([RX.deletion_auc(pipes0[m], Xte, yte, order, kmax) for m in kept])
    cons_rows.append(dict(dataset=n, ranking=label, halfsplit_tau=P.tau_b(r1, r2),
                          halfsplit_J5adj=P.adj_jaccard(r1, r2, min(5, d // 2), nulls[5]), deletion_auc=fid))
for m in kept:
    for e in methods:
        add(f"single:{m}:{e}", np.mean([phi[(m, e, s)] for s in ev], axis=0), np.mean([phi[(m, e, s)] for s in od], axis=0),
            np.mean([phi[(m, e, s)] for s in seeds], axis=0))
allphi = [p for s in seeds for p in by_seed[s]]
add("borda", RX.borda(h1), RX.borda(h2), RX.borda(allphi))
for l in P.LAMBDAS:
    add(f"consensus:{l}", P.consensus(h1, l), P.consensus(h2, l), P.consensus(allphi, l))
cons = pd.DataFrame(cons_rows); cons["selected_lambda"] = lam

res.to_csv(f"{dst}/{n}.csv", index=False)
pd.DataFrame([summary]).to_csv(f"{dst}/{n}_ozet.csv", index=False)
cons.to_csv(f"{dst}/{n}_cons.csv", index=False)
ph.to_csv(f"{dst}/{n}_phi.csv", index=False)
for suf in ["_perf.csv", "_folds.csv", "_desc.csv"] + (["_params.json"] if a.tuned else []):
    shutil.copy(f"{src}/{n}{suf}", f"{dst}/{n}{suf}")
print(n, "rebuilt; negative-sum perm vectors:", fixed, flush=True)
