#!/usr/bin/env bash
# Learning-rate candidate check (docs/revision/sensitivity_protocol.md, section "Inherited learning
# rate"). Evaluation only, unmasked primary grid: the non-selected candidate checkpoints of the
# self-selecting s0 runs are evaluated on the Phase 2 and Phase 3 SUN packs of their cell, with the
# best-validation-loss weights, exactly as the selected runs were. Output tree per rate,
# $OUT/lr<rate>/geo/r<r>/f<k>/<model>/{robustness,phase3}; for the cell's selected rate the primary
# evaluations are linked. Resumable (DONE markers). Workers share the cells:
#   WORKER=0 NWORKERS=2 GPU=0 scripts/run_lr_candidate_check.sh & WORKER=1 NWORKERS=2 GPU=1 ...
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
MODELS=${MODELS:-"ssl_imnet_99k_rcp_s0 ssl_imnet_99k_s0 ssl_colon_s0 ssl_colon_rcp_s0"}
LRS="0.00025 0.0005 0.001"
REPS=${REPS:-"0 1 2"}; FOLDS=${FOLDS:-"0 1 2 3 4"}
PRIMARY=${PRIMARY:-checkpoints/classification/cv}
OUT=${OUT:-checkpoints/classification/cv_lrcheck}
GPU=${GPU:-0}; WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}
SEEDS=(47 29 13)
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
TRAIN=(-m colonoscopy_ssl_robustness.classification.train_classification --roots data/roots.json)
best_ckpt() { find "$1" -name "*_SUN*_s${2}.pth" -o -name "*_s${2}.pth" | grep -v valauroc | head -1; }
evaluate() { # out exp model seed ckpt
  [ -e "$1/DONE" ] && return 0
  rm -rf "$1"; mkdir -p "$1"
  "$PYTHON" "${TRAIN[@]}" --exp-config "$2" --model-key "$3" --seed "$4" --parent-checkpoint "$5" \
    --output-dir "$1" > "$1.log" 2>&1
  touch "$1/DONE"
}
for r in $REPS; do
  seed=${SEEDS[$r]}
  for k in $FOLDS; do
    [ $(( (r * 5 + k) % NWORKERS )) -eq "$WORKER" ] || continue
    for model in $MODELS; do
      prim="$PRIMARY/geo/r$r/f$k/$model"
      sel=$(cat "$prim/selected_lr")
      for lr in $LRS; do
        base="$OUT/lr$lr/geo/r$r/f$k/$model"
        mkdir -p "$base"
        if [ "$(awk -v a="$lr" -v b="$sel" 'BEGIN{print (a+0==b+0)}')" = 1 ]; then
          for kind in robustness phase3; do [ -e "$base/$kind" ] || ln -s "$(realpath "$prim/$kind")" "$base/$kind"; done
          continue
        fi
        ckpt=$(best_ckpt "$prim/lr$lr" "$seed")
        [ -n "$ckpt" ] || { echo "no checkpoint in $prim/lr$lr" >&2; exit 1; }
        echo "$(date -u +%FT%TZ) r$r f$k $model lr$lr"
        evaluate "$base/robustness" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt"
        evaluate "$base/phase3" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt"
      done
    done
  done
done
echo "$(date -u +%FT%TZ) worker $WORKER finished"
