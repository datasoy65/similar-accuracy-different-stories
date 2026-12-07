# Similar Accuracy, Different Stories

Code, intermediate results and aggregation scripts for the article

> D. Atasoy, Ş. D. Nasin. *Similar Accuracy, Different Stories: Quantifying Explanation Instability Across Near-Equivalent Models on Tabular Data.*

The study trains logistic regression (`lr`), random forest (`rf`), XGBoost (`xgb`) and a multilayer perceptron (`mlp`) under five seeds on 47 OpenML-CC18 datasets and four case studies, keeps the near-equivalent models, explains them with SHAP, LIME and permutation importance, and measures agreement across models, methods and seeds. Every number, table and figure of the article is computed by `code/agg4.py` from the outputs stored in this repository.

An archived snapshot of the code and results is available on Zenodo: https://doi.org/10.5281/zenodo.23917933

## Requirements

Python 3 with the package versions used for the article:

    pip install -r requirements.txt

The datasets are downloaded from OpenML by their identifiers, so internet access is needed for any step that loads data.

## Reproduce the numbers, tables and figures (minutes)

The intermediate outputs of all experiments are included, so the analysis can be rerun without retraining any model. From the repository root:

    python code/agg4.py

This writes `results4/results.json` (every number reported in the article), CSV tables in `results4/` and the five figures in `figs4/`. The step that computes the mixed-type association descriptor downloads the 47 datasets from OpenML once and caches the result in `results4/assoc_cache.csv`. The file `results4/results.json` in the repository is the version used for the article.

`code/fill_tex4.py` inserts the numbers from `results4/results.json` into a LaTeX template whose placeholders have the form `«path|format»`, so that no number in the article is typed by hand:

    python code/fill_tex4.py template.tex filled.tex

## Rerun all experiments (many hours)

    bash code/run_all.sh

The script runs every step in order and skips datasets whose output already exists, so it can be restarted after an interruption. To rerun from scratch, first move or delete the output folders `out*`. The main experiment alone took about 13 hours of computation on two CPU cores. A single dataset can be run directly, for example German Credit (OpenML 31):

    python code/run_ext2.py --dataset 31 --name german_credit --seeds 5 --out out2/german_credit.csv
    python code/check_perm_raw.py --dataset 31 --name german_credit
    python code/rebuild_v3.py --name german_credit --src out2 --dst out3

`check_perm_raw.py` must run before `rebuild_v3.py`, because the final normalisation of the permutation importances uses the raw values it stores.

## Repository layout

| Path | Content |
|---|---|
| `code/aciklama_kararsizligi_pipeline*.py` | Experiment pipeline, versions 1 to 3 (the file name means "explanation instability pipeline"). Version 3 is used for all reported results; versions 1 and 2 are kept because version 3 imports their model, explanation and metric functions. |
| `code/run_ext2.py` | Main experiment for one dataset: near-equivalent set, explanations for every model, method and seed, pairwise agreement, consensus and deletion fidelity. |
| `code/rebuild_v3.py` | Turns the outputs of `run_ext2.py` (`out2/`) into the final outputs (`out3/`) with the version-3 normalisation and the exact chance level. |
| `code/run_tuned.py` | Sensitivity analysis with tuned hyperparameters. |
| `code/run_seedctrl.py` | Control experiment that changes one source of seed variation at a time. |
| `code/run_split3.py` | Repeated training/held-out splits. |
| `code/check_*.py` | Raw permutation importances, local fit of LIME and the SHAP configuration control. |
| `code/run_compas_grouped.py` | COMPAS with conceptual feature groups. |
| `code/agg4.py`, `code/agg4_extra.py` | Statistics, tables and figures of the article. |
| `code/fill_tex4.py` | Fills the numbers into the LaTeX source. |
| `code/run_all.sh` | Runs everything in order. |
| `code/list*.txt` | Dataset lists (OpenML identifier and name): main experiment, tuned subset, the eight datasets of the control experiments. |
| `out2/` | Main experiment, pipeline version 2 (input of `rebuild_v3.py`). |
| `out3/` | Main experiment, final version 3 (used for the article). |
| `out_tuned/`, `out_tuned3/` | Tuned models, versions 2 and 3. |
| `out_check/` | Raw permutation importances, LIME fit, SHAP control, COMPAS grouped. |
| `out_seedctrl/` | Sources of seed variation. |
| `out_split3_1/`, `out_split3_2/` | Two further training/held-out splits. |
| `results4/results.json` | All numbers reported in the article. |

For every dataset `<name>` (`cc18_<OpenML id>`, `german_credit`, `adult` or `compas`) an output folder contains:

| File | Content |
|---|---|
| `<name>.csv` | Agreement of every pair of importance vectors that differ in one component (`tau_b`, `J3_adj`, `J5_adj`, `J10_adj`). |
| `<name>_phi.csv` | Normalised importance vector for every model, method and seed. |
| `<name>_perf.csv`, `<name>_folds.csv` | Cross-validated balanced accuracy per model and per fold. |
| `<name>_ozet.csv` | Summary: near-equivalent set, tolerance, selected penalty (`ozet` = summary). |
| `<name>_cons.csv` | Split-half stability and deletion fidelity of single rankings, the mean rank (Borda) and the consensus rankings. |
| `<name>_desc.csv` | Dataset descriptors. |

Some data labels are in Turkish and are kept unchanged so that the stored outputs and the code stay consistent: in the column `axis`, `model` = model axis, `yontem` = method axis and `tohum` = seed axis.

## Relation to the article

| Article | Code | Output |
|---|---|---|
| Near-equivalent set, global importance, agreement measures | `aciklama_kararsizligi_pipeline_v3.py`, `run_ext2.py`, `rebuild_v3.py` | `out3/` |
| Consensus ranking and deletion fidelity | `run_ext2.py` (`borda`, `deletion_auc`), pipeline `consensus`, `choose_lambda` | `*_cons.csv` |
| Results, Tables 4 to 7, Figs. 1 to 5 | `agg4.py`, `agg4_extra.py` | `results4/`, `figs4/` |
| Sensitivity (i), tolerance floor | `agg4.py` (epsilon sensitivity) | `results4/results.json` |
| Sensitivity (ii), tuned models | `run_tuned.py` | `out_tuned3/` |
| Sensitivity (iii), permutation importance on 100 instances | `check_perm_raw2.py --mode n100` | `out_check/*_permraw_n100.csv` |
| Sensitivity (iv), rank-biased overlap | `agg4_extra.py` | `results4/results.json` |
| Sensitivity (v), mixed-type association | `agg4_extra.py` | `results4/assoc_cache.csv` |
| Control (vi), sources of seed variation | `run_seedctrl.py` | `out_seedctrl/` |
| Sensitivity (vii), repeated splits | `run_split3.py` | `out_split3_*/` |
| Sensitivity (viii), SHAP configuration and LIME fit | `check_shap_ctrl.py`, `check_lime_fit.py` | `out_check/` |
| Case study COMPAS with grouped features | `run_compas_grouped.py` | `out_check/compas_grouped*` |

## Notes on exact reproducibility

- In the main run, the random number generator of the kernel SHAP estimator (logistic regression and perceptron) was not seeded, as stated in the article. A full rerun therefore reproduces these values only approximately. All control experiments seed it.
- Rankings are obtained with `numpy.argsort`. When importances are tied, the order of tied features can depend on the NumPy version. With other package versions than those in `requirements.txt`, a few aggregate values computed directly from the importance vectors (the tolerance sensitivity and the analysis with permutation importance on 100 instances) can differ in the third decimal.

## License

MIT License, see `LICENSE`.
