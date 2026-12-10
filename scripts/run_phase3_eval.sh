#!/usr/bin/env bash
# Phase 3 evaluation (docs/revision/phase3_plan.md): evaluation only, on the checkpoints selected in
# Phase 2. For every regime, repetition, test fold and model with a finished Phase 2 cell:
#   phase3            Phase 3 SUN pack of the cell, best-validation-loss weights, frozen threshold
#   phase3_valauroc   the same pack, best-validation-AUROC weights and their own threshold (sensitivity)
#   polypgen          PolypGen external pack, best-validation-loss weights (geo only)
# Resumable (one marker per output). Workers share the grid by (repetition, fold) cell:
#   WORKER=0 NWORKERS=2 GPU=0 scripts/run_phase3_eval.sh & WORKER=1 NWORKERS=2 GPU=1 scripts/run_phase3_eval.sh
# The s2 encoders (deviation 20) are listed but have no Phase 2 cell in this grid, so they are skipped.
# Variables: MODELS REGIMES REPS FOLDS OUT REPORT_ROOT GPU WORKER NWORKERS PYTHON POLYPGEN
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
MODELS=${MODELS:-"sup_in1k sup_imnet ssl_imnet ssl_imnet_99k_s0 ssl_imnet_99k_s1 ssl_colon_s0 ssl_colon_s1 ssl_colon_ssl4gie ssl_colon_np ssl_imnet_99k_np ssl_colon_s2 ssl_imnet_99k_s2 ssl_colon_rcp_s2 ssl_imnet_99k_rcp_s2"}
REGIMES=${REGIMES:-"geo full"}
REPS=${REPS:-"0 1 2"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
OUT=${OUT:-checkpoints/classification/cv}
REPORT_ROOT=${REPORT_ROOT:-results/reporting_inputs/cv}
POLYPGEN=${POLYPGEN:-1}
GPU=${GPU:-0}; WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}
SEEDS=(47 29 13)
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
TRAIN=(-m colonoscopy_ssl_robustness.classification.train_classification --roots data/roots.json)

evaluate() { # out_dir exp model seed parent_ckpt
  "$PYTHON" "${TRAIN[@]}" --exp-config "$2" --model-key "$3" --seed "$4" --parent-checkpoint "$5" \
    --output-dir "$1" > "$1.log" 2>&1
}
report() { # run_dir exp subdir
  "$PYTHON" -m colonoscopy_ssl_robustness.utils.reporting_inputs --run-dir "$1" --exp-config "$2" \
    --reporting-root "$REPORT_ROOT/$3" > /dev/null
}
best_ckpt() { find "$1" -name "*_SUN*_s${2}.pth" -o -name "*_s${2}.pth" | grep -v valauroc | head -1; }
step() { # marker_dir exp model seed ckpt report_subdir
  local out=$1
  [ -e "$out/DONE" ] && return 0
  rm -rf "$out"; mkdir -p "$out"
  evaluate "$out" "$2" "$3" "$4" "$5"
  report "$out" "$2" "$6"
  touch "$out/DONE"
}

for regime in $REGIMES; do
  for r in $REPS; do
    seed=${SEEDS[$r]}
    for k in $FOLDS; do
      [ $(( (r * 5 + k) % NWORKERS )) -eq "$WORKER" ] || continue
      for model in $MODELS; do
        base="$OUT/$regime/r$r/f$k/$model"
        [ -e "$base/DONE" ] || continue          # no Phase 2 cell (e.g. norm-pix encoders in full)
        run=$(cat "$base/selected_run")
        ckpt=$(best_ckpt "$run" "$seed")
        sec=$(find "$run" -name "*_valauroc.pth" | head -1)
        echo "$(date -u +%FT%TZ) $regime r$r f$k $model"
        step "$base/phase3" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt" "$regime/phase3"
        [ -n "$sec" ] && step "$base/phase3_valauroc" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$sec" "$regime/phase3_valauroc"
        if [ "$regime" = geo ] && [ "$POLYPGEN" = 1 ]; then
          step "$base/polypgen" "exp/cv_polypgen.yaml" "$model" "$seed" "$ckpt" "$regime/polypgen"
        fi
      done
    done
  done
done
echo "$(date -u +%FT%TZ) worker $WORKER finished"
