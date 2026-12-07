#!/usr/bin/env bash
# SSL-Colon-SSL4GIE refitted with the rate of SSL-Colon-rcp s0 (deviation 18, post hoc, raised in internal
# review). The primary grid gives SSL-Colon-SSL4GIE the rate selected for SSL-Colon s0 (analysis_plan.md,
# section 2). For H3-B2 (phase3_plan.md, section 7) the released checkpoint is a further run of the SSL4GIE
# recipe, so this sensitivity analysis gives it the rate of SSL-Colon-rcp s0, as each s1 run takes the rate
# of the s0 run of its corpus and recipe. Only the geo cells where the two rates differ are refitted; the
# other cells are the primary runs. Training, checkpoint selection, thresholds and evaluation (Phase 2 and
# Phase 3 SUN packs, best-validation-loss and best-validation-AUROC weights) are those of run_cv_grid.sh
# and run_phase3_eval.sh.
#
#   BASE=<grid root with the selections> OUT=<output root> GPU=0 scripts/run_ssl4gie_rcp_rate.sh
# Variables: BASE OUT REPS FOLDS GPU WORKER NWORKERS PYTHON EXTRA_ARGS (passed to every training and
# evaluation call, e.g. the options of the grid that BASE comes from)
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
BASE=${BASE:-checkpoints/classification/cv}
OUT=${OUT:-checkpoints/classification/cv_ssl4gie_rcp_rate}
REPS=${REPS:-"0 1 2"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
GPU=${GPU:-0}; WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
SEEDS=(47 29 13)
MODEL=ssl_colon_ssl4gie; SRC=ssl_colon_rcp_s0
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
TRAIN=(-m colonoscopy_ssl_robustness.classification.train_classification --roots data/roots.json)

run() { # out_dir args...: one training or evaluation call, log next to the output
  local out=$1; shift
  "$PYTHON" "${TRAIN[@]}" "$@" --output-dir "$out" $EXTRA_ARGS > "$out.log" 2>&1
}
evaluate() { # marker_dir exp seed ckpt
  local out=$1
  [ -e "$out/DONE" ] && return 0
  rm -rf "$out"; mkdir -p "$out"
  run "$out" --exp-config "$2" --model-key "$MODEL" --seed "$3" --parent-checkpoint "$4"
  touch "$out/DONE"
}
best_ckpt() { find "$1" -name "*_SUN*_s${2}.pth" -o -name "*_s${2}.pth" | grep -v valauroc | head -1; }

mkdir -p "$OUT"
for r in $REPS; do
  seed=${SEEDS[$r]}
  for k in $FOLDS; do
    [ $(( (r * 5 + k) % NWORKERS )) -eq "$WORKER" ] || continue
    src=$(cat "$BASE/geo/r$r/f$k/$SRC/selected_lr")
    cur=$(cat "$BASE/geo/r$r/f$k/$MODEL/selected_lr")
    base="$OUT/geo/r$r/f$k/$MODEL"
    echo "r$r f$k $MODEL primary $cur, $SRC $src" >> "$OUT/rates.txt"
    [ "$src" = "$cur" ] && continue
    [ -e "$base/DONE" ] && continue
    mkdir -p "$base"
    run_dir="$base/lr$src"
    if [ ! -e "$run_dir/DONE" ]; then
      mkdir -p "$run_dir"
      run "$run_dir" --exp-config "exp/cv_finetune_r${r}_f${k}.yaml" --model-key "$MODEL" --seed "$seed" \
        --override augmentation=geo --override "lr=$src" --secondary-selection val_auroc --skip-test-eval
      touch "$run_dir/DONE"
    fi
    echo "$src" > "$base/selected_lr"; echo "$run_dir" > "$base/selected_run"; echo "$SRC" > "$base/lr_source"
    ckpt=$(best_ckpt "$run_dir" "$seed"); sec=$(find "$run_dir" -name "*_valauroc.pth" | head -1)
    evaluate "$base/robustness" "exp/cv_robustness_r${r}_f${k}.yaml" "$seed" "$ckpt"
    evaluate "$base/phase3" "exp/cv_phase3_r${r}_f${k}.yaml" "$seed" "$ckpt"
    if [ -n "$sec" ]; then
      evaluate "$base/robustness_valauroc" "exp/cv_robustness_r${r}_f${k}.yaml" "$seed" "$sec"
      evaluate "$base/phase3_valauroc" "exp/cv_phase3_r${r}_f${k}.yaml" "$seed" "$sec"
    fi
    touch "$base/DONE"
  done
done
echo "$(date -u +%FT%TZ) worker $WORKER finished" >> "$OUT/rates.txt"
