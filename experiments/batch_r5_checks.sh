#!/bin/bash
#SBATCH --job-name=chagas_r5_checks
#SBATCH --output=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt/experiments/logs/r5_checks.out
#SBATCH --error=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt/experiments/logs/r5_checks.err
#SBATCH --time=0-03:00:00

#SBATCH --mail-type=ALL
#SBATCH --mail-user=kelvinkn@stanford.edu

#SBATCH --account=nlp
#SBATCH --partition=jag-standard
#SBATCH --mem=32g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Analyses of saved predictions and public metadata behind paper/numbers_r5.tex
# (DECISIONS.md D-2026-12-19-1).  No model is run.
#   length_rank.py         LENGTH_RANK*.csv, DURATION_ONLY.csv, HARD_NEG_PROXY.csv
#   length_association.py  LENGTH_ASSOCIATION*.csv
#   two_level.py           TWO_LEVEL.csv, SEED_PAIRS.csv, SEX_STRATA.csv (bootstrap)
#   sbatch experiments/batch_r5_checks.sh
set -euo pipefail
WT=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt
PY=/juice2/scr2/kelvinkn/conda_envs/physionet/bin/python
cd "$WT"
for script in length_rank length_association two_level; do
  echo "===== $script ====="
  $PY experiments/$script.py
done
echo "===== DONE ====="
