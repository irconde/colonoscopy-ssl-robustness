#!/usr/bin/env bash
# Cross-validation grid: regime (geo, then full) x repetition (0-2) x test fold (0-4) x model.
# Repetition r uses partition sun_cv5_r<r> and training seed SEEDS[r] (47, 29, 13).
#
# geo: learning rate selected per cell among LRS by the lowest validation loss of models that
#      select their own rate (sup_in1k, ssl_imnet, ssl_imnet_99k_s0, ssl_colon_s0); candidates are
#      trained with --skip-test-eval; the others reuse a selected rate (LR_SOURCE below).
# full: every model reuses the rate selected in geo for the same repetition, fold and model.
# Every kept run (the selected one) is evaluated on the robustness pack of its fold from its best
# checkpoint (validation loss, frozen validation threshold); its clean condition is the test
# evaluation of the run. The checkpoint with the best validation AUROC is evaluated the same way,
# with thresholds computed on validation at its own epoch, as a sensitivity analysis (valauroc).
#
# Resumable: a cell is skipped when its DONE marker exists. Several workers share the grid by
# (repetition, fold) cell:
#   WORKER=0 NWORKERS=2 GPU=0 scripts/run_cv_grid.sh & WORKER=1 NWORKERS=2 GPU=1 scripts/run_cv_grid.sh
# The s2 encoders (deviation 20) are not in the default MODELS: they are run on the masked grid only
# (scripts/run_cv_mask_s2.sh); their LR_SOURCE entries mirror those of s1.
# Variables: MODELS REGIMES REPS FOLDS LRS OUT REPORT_ROOT GPU WORKER NWORKERS PYTHON EXTRA_ARGS
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
MODELS=${MODELS:-"sup_in1k ssl_imnet ssl_imnet_99k_s0 ssl_imnet_99k_s1 ssl_colon_s0 ssl_colon_s1 ssl_colon_ssl4gie sup_imnet"}
REGIMES=${REGIMES:-"geo full"}
REPS=${REPS:-"0 1 2"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
LRS=${LRS:-"0.00025 0.0005 0.001"}
OUT=${OUT:-checkpoints/classification/cv}
REPORT_ROOT=${REPORT_ROOT:-results/reporting_inputs/cv}
GPU=${GPU:-0}; WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
SEEDS=(47 29 13)
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1

declare -A LR_SOURCE=([ssl_colon_s1]=ssl_colon_s0 [ssl_colon_ssl4gie]=ssl_colon_s0 [ssl_imnet_99k_s1]=ssl_imnet_99k_s0 [sup_imnet]=sup_in1k [ssl_colon_rcp_s1]=ssl_colon_rcp_s0 [ssl_imnet_99k_rcp_s1]=ssl_imnet_99k_rcp_s0
  [ssl_colon_s2]=ssl_colon_s0 [ssl_imnet_99k_s2]=ssl_imnet_99k_s0 [ssl_colon_rcp_s2]=ssl_colon_rcp_s0 [ssl_imnet_99k_rcp_s2]=ssl_imnet_99k_rcp_s0)
TRAIN=(-m colonoscopy_ssl_robustness.classification.train_classification --roots data/roots.json)

train() { # out_dir exp model seed regime lr extra...
  local out=$1 exp=$2 model=$3 seed=$4 regime=$5 lr=$6; shift 6
  "$PYTHON" "${TRAIN[@]}" --exp-config "$exp" --model-key "$model" --seed "$seed" \
    --override "augmentation=$regime" --override "lr=$lr" --secondary-selection val_auroc \
    --output-dir "$out" $EXTRA_ARGS "$@" > "$out.log" 2>&1
}

robust() { # out_dir rep fold model seed parent_ckpt
  local out=$1 r=$2 k=$3 model=$4 seed=$5 parent=$6
  "$PYTHON" "${TRAIN[@]}" --exp-config "exp/cv_robustness_r${r}_f${k}.yaml" --model-key "$model" --seed "$seed" \
    --parent-checkpoint "$parent" --output-dir "$out" $EXTRA_ARGS > "$out.log" 2>&1
}

copy_finetune() { # run_dir dest: validation-only runs have no test outputs; keep metrics and val outputs
  mkdir -p "$2"
  find "$1" -maxdepth 3 \( -name "*.metrics.json" -o -name "*_val_outputs.csv" -o -name "config.yaml" \) -exec cp {} "$2"/ \;
}

report() { # run_dir exp subdir
  "$PYTHON" -m colonoscopy_ssl_robustness.utils.reporting_inputs --run-dir "$1" --exp-config "$2" \
    --reporting-root "$REPORT_ROOT/$3" > /dev/null
}

best_ckpt() { find "$1" -name "*_SUN*_s${2}.pth" -o -name "*_s${2}.pth" | grep -v valauroc | head -1; }

for regime in $REGIMES; do
  for r in $REPS; do
    seed=${SEEDS[$r]}
    for k in $FOLDS; do
      exp="exp/cv_finetune_r${r}_f${k}.yaml"
      for model in $MODELS; do
        # A worker owns whole (repetition, fold) cells in both regimes, so the models that reuse a
        # selected learning rate never wait for another worker.
        [ $(( (r * 5 + k) % NWORKERS )) -eq "$WORKER" ] || continue
        base="$OUT/$regime/r$r/f$k/$model"
        [ -e "$base/DONE" ] && continue
        mkdir -p "$base"
        if [ "$regime" = geo ] && [ -z "${LR_SOURCE[$model]:-}" ]; then
          cands=()
          for lr in $LRS; do
            c="$base/lr$lr"
            [ -e "$c/DONE" ] || { mkdir -p "$c"; train "$c" "$exp" "$model" "$seed" geo "$lr" --skip-test-eval && touch "$c/DONE"; }
            cands+=("$c")
          done
          read -r lr run _ _ < <("$PYTHON" scripts/best_val_loss.py "${cands[@]}")
          echo "$lr" > "$base/selected_lr"; echo "$run" > "$base/selected_run"
        else
          src=$model
          [ "$regime" = geo ] && src=${LR_SOURCE[$model]}
          sel="$OUT/geo/r$r/f$k/$src/selected_lr"
          while [ ! -e "$sel" ]; do sleep 60; done   # produced by the worker that owns that cell
          lr=$(cat "$sel")
          run="$base/lr$lr"
          if [ ! -e "$run/DONE" ]; then mkdir -p "$run"; train "$run" "$exp" "$model" "$seed" "$regime" "$lr" --skip-test-eval && touch "$run/DONE"; fi
          echo "$lr" > "$base/selected_lr"; echo "$run" > "$base/selected_run"
          echo "${src}" > "$base/lr_source"
        fi
        ckpt=$(best_ckpt "$run" "$seed")
        sec=$(find "$run" -name "*_valauroc.pth" | head -1)
        robust "$base/robustness" "$r" "$k" "$model" "$seed" "$ckpt"
        copy_finetune "$run" "$REPORT_ROOT/$regime/finetune/r$r/f$k/$model"
        report "$base/robustness" "exp/cv_robustness_r${r}_f${k}.yaml" "$regime/robustness"
        if [ -n "$sec" ]; then
          robust "$base/robustness_valauroc" "$r" "$k" "$model" "$seed" "$sec"
          report "$base/robustness_valauroc" "exp/cv_robustness_r${r}_f${k}.yaml" "$regime/robustness_valauroc"
        fi
        touch "$base/DONE"
      done
    done
  done
done
