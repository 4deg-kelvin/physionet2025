#!/bin/bash
#SBATCH --job-name=chagas_r5_short
#SBATCH --output=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt/experiments/logs/r5_short.out
#SBATCH --error=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt/experiments/logs/r5_short.err
#SBATCH --time=0-06:00:00

#SBATCH --mail-type=ALL
#SBATCH --mail-user=kelvinkn@stanford.edu

#SBATCH --account=nlp
#SBATCH --partition=jag-standard
#SBATCH --mem=60g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:titanrtx:1

# Round-5 short-record check (PLAN_R5.md): re-score the round-3 entry on Test A with records
# shorter than the 5 s window tiled to fill it (predict_batched.py --short-record-mode tile;
# the judged run_model.py path and the entry's own setting, pad, are untouched), report it
# (eval_report.py, A only), then rebuild results/SHORT_RECORDS.{md,csv} with the tile rows.
#
#   sbatch --dependency=afterok:<cpu tests id> experiments/batch_r5_short.sh
set -euo pipefail

WT=/juice2/scr2/kelvinkn/other_work/edwards/improve_wt
FIX=/juice2/scr2/kelvinkn/other_work/edwards/fixbranch_test
PY=/juice2/scr2/kelvinkn/conda_envs/physionet/bin/python
MODEL=$WT/experiments/results/entry_final_r3/model
OUT=$WT/experiments/results/entry_final_r3_tile
TEST_A=$FIX/data_test
CAP=14.5

mkdir -p "$WT/experiments/logs" "$OUT"
cd "$WT"
test -f "$MODEL/chagas_manifest.json" || { echo "missing $MODEL"; exit 1; }
test -d "$TEST_A" || { echo "missing $TEST_A"; exit 1; }

echo "===== ENV ====="
hostname
date
git -C "$WT" rev-parse HEAD
$PY -c "import torch; print('torch', torch.__version__, '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo "===== SCORE Test A with short records tiled ====="
$PY experiments/predict_batched.py -m "$MODEL" -d "$TEST_A" -o "$OUT/raw_predictions_A.csv" \
    --cap-gib "$CAP" --short-record-mode tile
$PY experiments/eval_report.py --name "entry_final_r3 (short records tiled)" \
    --preds-a "$OUT/raw_predictions_A.csv" --data "$TEST_A" --out-dir "$OUT" > "$OUT/eval_report.log"
sed -n '1,30p' "$OUT/report.md"

echo "===== records >= 5 s must be unchanged ====="
$PY - "$WT/experiments/results/entry_final_r3/predictions_A.csv" "$OUT/predictions_A.csv" <<'PYEOF'
import sys
import numpy as np, pandas as pd
pad, tile = (pd.read_csv(p, dtype={'stem': str}, low_memory=False).set_index('stem') for p in sys.argv[1:3])
tile = tile.loc[pad.index]
long_ = pad['duration_s'] >= 5.0
d = (tile['prob'] - pad['prob']).abs()
print(f'>= 5 s: n={int(long_.sum())}, max |dprob| = {d[long_].max():.3e}')
print(f'<  5 s: n={int((~long_).sum())}, mean |dprob| = {d[~long_].mean():.4f}, max = {d[~long_].max():.4f}')
if d[long_].max() >= 1e-4:
    print('WARN: records >= 5 s moved by more than 1e-4 (batched vs saved path); check before using the tile rows')
PYEOF

echo "===== SHORT_RECORDS (pad, removed, tile) ====="
$PY experiments/short_records.py
echo "===== DONE ====="
date
