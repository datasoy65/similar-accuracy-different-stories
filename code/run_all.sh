#!/bin/bash
# Reruns every experiment of the article from scratch, then the aggregation.
# Run from the repository root:  bash code/run_all.sh
# The full run took about 13 hours of computation on two CPU cores (main pipeline alone);
# the control experiments add several hours. Each step skips datasets whose output exists,
# so an interrupted run can be restarted. Logs are written to logs/.
set -u
cd "$(dirname "$0")/.."
mkdir -p out2 out_tuned out_check out_seedctrl out_split3_1 out_split3_2 out3 out_tuned3 logs

did_of() { python3 -c "import pandas as pd; print(int(pd.read_csv('$1').did.iloc[0]))"; }

# 1. Main experiment: 47 OpenML-CC18 datasets, Adult and COMPAS (pipeline version 2) -> out2/
for list in code/list2_a.txt code/list2_b.txt; do
  while read -r did name; do
    [ -z "$did" ] && continue
    [ -f "out2/${name}_desc.csv" ] && { echo "skip main $name"; continue; }
    python3 code/run_ext2.py --dataset "$did" --name "$name" --seeds 5 --out "out2/${name}.csv" > "logs/main_${name}.log" 2>&1
    echo "main $name rc=$?"
  done < "$list"
done

# 2. Tuned models on the 18 datasets with at most 1000 instances -> out_tuned/
for list in code/list_tuned_a.txt code/list_tuned_b.txt; do
  while read -r did name; do
    [ -z "$did" ] && continue
    [ -f "out_tuned/${name}_desc.csv" ] && { echo "skip tuned $name"; continue; }
    python3 code/run_tuned.py --dataset "$did" --name "$name" --out "out_tuned/${name}.csv" > "logs/tuned_${name}.log" 2>&1
    echo "tuned $name rc=$?"
  done < "$list"
done

# 3. Checks on every dataset of the main experiment -> out_check/
for f in out2/*_desc.csv; do
  name=$(basename "$f" _desc.csv); did=$(did_of "$f")
  [ -f "out_check/${name}_permraw.csv" ] || python3 code/check_perm_raw.py --dataset "$did" --name "$name" > "logs/permraw_${name}.log" 2>&1
  [ -f "out_check/${name}_limefit.csv" ] || python3 code/check_lime_fit.py --dataset "$did" --name "$name" > "logs/limefit_${name}.log" 2>&1
  [ -f "out_check/${name}_permraw_n100.csv" ] || python3 code/check_perm_raw2.py --dataset "$did" --name "$name" --mode n100 > "logs/permn100_${name}.log" 2>&1
  if [ "$name" != "adult" ]; then
    [ -f "out_check/${name}_shapctrl.csv" ] || python3 code/check_shap_ctrl.py --dataset "$did" --name "$name" > "logs/shapctrl_${name}.log" 2>&1
  fi
  echo "checks $name done"
done
for f in out_tuned/*_desc.csv; do
  name=$(basename "$f" _desc.csv); did=$(did_of "$f")
  [ -f "out_check/${name}_permraw_tuned.csv" ] || python3 code/check_perm_raw2.py --dataset "$did" --name "$name" --mode tuned > "logs/permtuned_${name}.log" 2>&1
done
[ -f out_check/compas_grouped_desc.csv ] || python3 code/run_compas_grouped.py > logs/compas_grouped.log 2>&1

# 4. Final outputs with the version-3 rules -> out3/, out_tuned3/
for f in out2/*_desc.csv; do
  name=$(basename "$f" _desc.csv)
  [ -f "out3/${name}_desc.csv" ] || python3 code/rebuild_v3.py --name "$name" --src out2 --dst out3 > "logs/rebuild_${name}.log" 2>&1
done
for f in out_tuned/*_desc.csv; do
  name=$(basename "$f" _desc.csv)
  [ -f "out_tuned3/${name}_desc.csv" ] || python3 code/rebuild_v3.py --name "$name" --src out_tuned --dst out_tuned3 --tuned > "logs/rebuild_tuned_${name}.log" 2>&1
done

# 5. Control experiment on the sources of seed variation, eight datasets -> out_seedctrl/
while read -r did name; do
  [ -f "out_seedctrl/${name}.csv" ] || python3 code/run_seedctrl.py --dataset "$did" --name "$name" > "logs/seedctrl_${name}.log" 2>&1
  echo "seedctrl $name done"
done < code/list_control8.txt

# 6. Two further training/held-out splits on the same eight datasets -> out_split3_1/, out_split3_2/
for sp in 1 2; do
  while read -r did name; do
    [ -f "out_split3_${sp}/${name}_desc.csv" ] || python3 code/run_split3.py --dataset "$did" --name "$name" --split "$sp" --out "out_split3_${sp}/${name}.csv" > "logs/split${sp}_${name}.log" 2>&1
    echo "split$sp $name done"
  done < code/list_control8.txt
done

# 7. Statistics, tables and figures -> results4/, figs4/
python3 code/agg4.py
