#!/bin/bash
#SBATCH --job-name=chagas_r5
#SBATCH --output=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt/experiments/logs/r5_%a.out
#SBATCH --error=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt/experiments/logs/r5_%a.err
#SBATCH --time=2-00:00:00
#SBATCH --array=0-5%4

#SBATCH --mail-type=ALL
#SBATCH --mail-user=kelvinkn@stanford.edu

#SBATCH --account=nlp
#SBATCH --partition=jag-standard
#SBATCH --mem=60g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:titanrtx:1

# Round-5 comparator (PLAN_R5.md): the frozen ECG-FM encoder trained to convergence.
# Every config is r3_W1 / r3_W1R with stage 2 skipped and stage 1 run to the stopping
# rule stage 2 had (max 16 epochs, early stopping patience 3 on validation S7 TPR@5%):
#   F1  frozen, 5 s windows                    seeds 42-44
#   F1R frozen, 5 s windows + ranking loss     seeds 42-44
# At most 4 tasks at once (%4).  Each task runs experiments/run_r3.sh exactly as round 3
# did (unmodified train_model.py, Test A and C with predict_batched.py, 2.5 s test-time
# windows, report, run_info.json).
#
#   sbatch --dependency=afterok:<smoke id> experiments/batch_r5.sh
#
# Then the table: sbatch --dependency=afterany:<array id> experiments/batch_r5_table.sh
set -euo pipefail

WT=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt
FIX=/juice2/scr2/kelvinkn/other_work/edwards/fixbranch_test
CONFIGS=(
  r5_F1_s42 r5_F1_s43 r5_F1_s44
  r5_F1R_s42 r5_F1R_s43 r5_F1R_s44
)
CFG="$WT/experiments/configs/r5/${CONFIGS[$SLURM_ARRAY_TASK_ID]}.yaml"
mkdir -p "$WT/experiments/logs" "$WT/experiments/results"
cd "$WT"
test -f "$CFG" || { echo "missing $CFG"; exit 1; }
test -d "$FIX/data_train_full" || { echo "missing $FIX/data_train_full"; exit 1; }
test -f "$WT/experiments/data/record_durations.csv" || { echo "missing record_durations.csv"; exit 1; }
echo "array task $SLURM_ARRAY_TASK_ID -> $(basename "$CFG")"

bash experiments/run_r3.sh "$CFG" "$FIX/data_train_full"
