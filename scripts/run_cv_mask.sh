#!/usr/bin/env bash
# Viewport-mask sensitivity analysis (deviation 19). Post hoc. Geo regime, the 15 cells of the primary
# grid, every geo encoder-run. Each cell re-fine-tunes the encoder once, at the learning rate selected for
# that cell in the primary grid ($PRIMARY/geo/r<r>/f<k>/<model>/selected_lr), with the common corner mask
# (--viewport-mask $MASK) applied after the 224 resize in train, val and test. Seeds, early stopping,
# checkpoint selection (validation loss; validation AUROC as sensitivity) and frozen thresholds are those
# of run_cv_grid.sh. Each kept run is evaluated on the Phase 2 robustness pack and the Phase 3 pack of its
# cell from both checkpoints. Checkpoints are saved without optimizer state, so an interrupted fine-tune
# restarts from scratch. Resumable at the level of runs and evaluations (DONE markers).
#
#   WORKER=0 NWORKERS=2 GPU=0 scripts/run_cv_mask.sh & WORKER=1 NWORKERS=2 GPU=1 scripts/run_cv_mask.sh
# The s2 encoders (deviation 20) have no cell in the primary grid: they take the rate selected there for
# the s0 run of their arm (LR_SOURCE, as s1 does in run_cv_grid.sh), and lr_source records it.
# scripts/run_cv_mask_s2.sh adds the other candidate rates and the self-selected rate.
# Variables: MASK MODELS REPS FOLDS PRIMARY OUT REPORT_ROOT GPU WORKER NWORKERS PYTHON
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
MASK=${MASK:?set MASK to the boolean 224x224 .npy}
MODELS=${MODELS:-"sup_in1k sup_imnet ssl_imnet ssl_imnet_99k_s0 ssl_imnet_99k_s1 ssl_colon_s0 ssl_colon_s1 ssl_colon_ssl4gie ssl_colon_np ssl_imnet_99k_np ssl_colon_rcp_s0 ssl_colon_rcp_s1 ssl_imnet_99k_rcp_s0 ssl_imnet_99k_rcp_s1 ssl_colon_s2 ssl_imnet_99k_s2 ssl_colon_rcp_s2 ssl_imnet_99k_rcp_s2"}
REPS=${REPS:-"0 1 2"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
PRIMARY=${PRIMARY:-checkpoints/classification/cv}
OUT=${OUT:-checkpoints/classification/cv_mask}
REPORT_ROOT=${REPORT_ROOT:-$OUT/reporting_inputs}
GPU=${GPU:-0}; WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}
SEEDS=(47 29 13)
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
TRAIN=(-m colonoscopy_ssl_robustness.classification.train_classification --roots data/roots.json)
MASK_ARGS=(--viewport-mask "$MASK")
declare -A LR_SOURCE=([ssl_colon_s2]=ssl_colon_s0 [ssl_imnet_99k_s2]=ssl_imnet_99k_s0 [ssl_colon_rcp_s2]=ssl_colon_rcp_s0 [ssl_imnet_99k_rcp_s2]=ssl_imnet_99k_rcp_s0)

train() { # out_dir exp model seed lr
  rm -rf "$1"; mkdir -p "$1"   # no optimizer state: never resume a partial fine-tune
  "$PYTHON" "${TRAIN[@]}" --exp-config "$2" --model-key "$3" --seed "$4" \
    --override augmentation=geo --override "lr=$5" --override save_optimizer_state=false \
    --secondary-selection val_auroc --skip-test-eval --output-dir "$1" "${MASK_ARGS[@]}" > "$1.log" 2>&1
  touch "$1/DONE"
}
evaluate() { # out_dir exp model seed parent_ckpt report_subdir
  [ -e "$1/DONE" ] && return 0
  rm -rf "$1"; mkdir -p "$1"
  "$PYTHON" "${TRAIN[@]}" --exp-config "$2" --model-key "$3" --seed "$4" --parent-checkpoint "$5" \
    --output-dir "$1" "${MASK_ARGS[@]}" > "$1.log" 2>&1
  "$PYTHON" -m colonoscopy_ssl_robustness.utils.reporting_inputs --run-dir "$1" --exp-config "$2" \
    --reporting-root "$REPORT_ROOT/$6" > /dev/null
  touch "$1/DONE"
}
best_ckpt() { find "$1" -name "*_SUN*_s${2}.pth" -o -name "*_s${2}.pth" | grep -v valauroc | head -1; }

for r in $REPS; do
  seed=${SEEDS[$r]}
  for k in $FOLDS; do
    [ $(( (r * 5 + k) % NWORKERS )) -eq "$WORKER" ] || continue
    for model in $MODELS; do
      base="$OUT/geo/r$r/f$k/$model"
      [ -e "$base/DONE" ] && continue
      sel="$PRIMARY/geo/r$r/f$k/$model/selected_lr"; src=primary
      if [ ! -e "$sel" ] && [ -n "${LR_SOURCE[$model]:-}" ]; then
        src=${LR_SOURCE[$model]}; sel="$PRIMARY/geo/r$r/f$k/$src/selected_lr"
      fi
      [ -e "$sel" ] || { echo "missing $sel" >&2; exit 1; }
      lr=$(cat "$sel"); run="$base/lr$lr"
      mkdir -p "$base"
      echo "$(date -u +%FT%TZ) r$r f$k $model lr=$lr"
      [ -e "$run/DONE" ] || train "$run" "exp/cv_finetune_r${r}_f${k}.yaml" "$model" "$seed" "$lr"
      echo "$lr" > "$base/selected_lr"; echo "$run" > "$base/selected_run"; echo "$src" > "$base/lr_source"
      ckpt=$(best_ckpt "$run" "$seed")
      sec=$(find "$run" -name "*_valauroc.pth" | head -1)
      [ -n "$ckpt" ] && [ -n "$sec" ] || { echo "checkpoints missing in $run" >&2; exit 1; }
      evaluate "$base/robustness" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt" geo/robustness
      evaluate "$base/robustness_valauroc" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$sec" geo/robustness_valauroc
      evaluate "$base/phase3" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt" geo/phase3
      evaluate "$base/phase3_valauroc" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$sec" geo/phase3_valauroc
      touch "$base/DONE"
    done
  done
done
echo "$(date -u +%FT%TZ) mask worker $WORKER finished"
