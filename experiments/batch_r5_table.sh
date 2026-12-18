#!/bin/bash
#SBATCH --job-name=chagas_r5_table
#SBATCH --output=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt/experiments/logs/r5_table.out
#SBATCH --error=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt/experiments/logs/r5_table.err
#SBATCH --time=0-03:00:00

#SBATCH --mail-type=ALL
#SBATCH --mail-user=kelvinkn@stanford.edu

#SBATCH --account=nlp
#SBATCH --partition=jag-standard
#SBATCH --mem=32g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Round-5 tables (PLAN_R5.md section 3): the frozen-to-convergence runs against the round-3
# fine-tuned runs, from saved predictions, under the round-3 rule machinery.
#   R5_TABLE_<A|C>    every group against W1 (primary comparison F1 vs W1; B0 for context)
#   R5_TABLE_R_<A|C>  F1R against W1R (secondary comparison)
# then experiments/r5_verdict.py applies the PLAN_R5 verdict and the convergence check
# (results/R5_VERDICT.md, R5_VERDICT.csv, R5_CONVERGENCE.csv).
# CPU-only: bootstrap resampling over the test patients, no model is run.
#   sbatch --dependency=afterany:<array id> experiments/batch_r5_table.sh
set -euo pipefail
WT=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt
PY=/juice2/scr2/kelvinkn/conda_envs/physionet/bin/python
cd "$WT"
UNIT=${BOOTSTRAP_UNIT:-patient}
echo "bootstrap unit: $UNIT"
for W in A C; do
  $PY experiments/aggregate.py \
    --group W1=r3_W1_s42,r3_W1_s43,r3_W1_s44 \
    --group F1=r5_F1_s42,r5_F1_s43,r5_F1_s44 \
    --group F1R=r5_F1R_s42,r5_F1R_s43,r5_F1R_s44 \
    --group W1R=r3_W1R_s42,r3_W1R_s43,r3_W1R_s44 \
    --group B0=r3_B0_s42,r3_B0_s43,r3_B0_s44 \
    --baseline W1 --rule r3 --bootstrap-unit "$UNIT" --which $W --out experiments/results/R5_TABLE_$W
  $PY experiments/aggregate.py \
    --group W1R=r3_W1R_s42,r3_W1R_s43,r3_W1R_s44 \
    --group F1R=r5_F1R_s42,r5_F1R_s43,r5_F1R_s44 \
    --baseline W1R --rule r3 --bootstrap-unit "$UNIT" --which $W --out experiments/results/R5_TABLE_R_$W
done
$PY experiments/r5_verdict.py
echo "===== DONE ====="
