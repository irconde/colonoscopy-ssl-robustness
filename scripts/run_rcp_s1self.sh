#!/usr/bin/env bash
# s1 self-selection for the SSL4GIE-recipe runs on the unmasked primary grid (docs/revision/
# sensitivity_protocol.md, section "Inherited learning rate"). Post hoc, raised in internal review. In the
# primary grid each rcp s1 run reuses the rate selected for its rcp s0 run. Here ssl_imnet_99k_rcp_s1 and
# ssl_colon_rcp_s1 are also trained at the other two primary candidate rates of every geo cell, with the
# training call of run_cv_grid.sh (no viewport mask, same configs and seeds; the optimizer state is not
# saved), and select their own rate by the lowest validation loss, ties to the smaller rate, as the s0
# runs do. The run at the inherited rate is the primary run, linked and not retrained; when it is selected,
# its evaluations are linked too, otherwise the selected run is evaluated as in run_cv_grid.sh and
# run_phase3_eval.sh (Phase 2 and Phase 3 SUN packs, best-validation-loss and best-validation-AUROC weights).
#
#   WORKER=0 NWORKERS=2 GPU=0 scripts/run_rcp_s1self.sh & WORKER=1 NWORKERS=2 GPU=1 scripts/run_rcp_s1self.sh
# Variables: BASE OUT REPS FOLDS GPU WORKER NWORKERS PYTHON
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
BASE=${BASE:-checkpoints/classification/cv}
OUT=${OUT:-checkpoints/classification/cv_rcp_s1self}
REPS=${REPS:-"0 1 2"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
GPU=${GPU:-0}; WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}
MODELS="ssl_imnet_99k_rcp_s1 ssl_colon_rcp_s1"
LRS="0.00025 0.0005 0.001"
SEEDS=(47 29 13)
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
TRAIN=(-m colonoscopy_ssl_robustness.classification.train_classification --roots data/roots.json)
[ "$(realpath -m "$OUT")" != "$(realpath -m "$BASE")" ] || { echo "OUT must not be BASE" >&2; exit 2; }

train() { # out_dir exp model seed lr
  local out=$1
  rm -rf "$out"; mkdir -p "$out"
  "$PYTHON" "${TRAIN[@]}" --exp-config "$2" --model-key "$3" --seed "$4" \
    --override augmentation=geo --override "lr=$5" --secondary-selection val_auroc \
    --override save_optimizer_state=false --skip-test-eval --output-dir "$out" > "$out.log" 2>&1
  touch "$out/DONE"
}
evaluate() { # out_dir exp model seed parent_ckpt
  [ -e "$1/DONE" ] && return 0
  rm -rf "$1"; mkdir -p "$1"
  "$PYTHON" "${TRAIN[@]}" --exp-config "$2" --model-key "$3" --seed "$4" --parent-checkpoint "$5" \
    --output-dir "$1" > "$1.log" 2>&1
  touch "$1/DONE"
}
best_ckpt() { find "$1" -name "*_SUN*_s${2}.pth" -o -name "*_s${2}.pth" | grep -v valauroc | head -1; }
KINDS="robustness robustness_valauroc phase3 phase3_valauroc"

for r in $REPS; do
  seed=${SEEDS[$r]}
  for k in $FOLDS; do
    [ $(( (r * 5 + k) % NWORKERS )) -eq "$WORKER" ] || continue
    for model in $MODELS; do
      base="$OUT/geo/r$r/f$k/$model"
      prim="$BASE/geo/r$r/f$k/$model"
      [ -e "$base/DONE" ] && continue
      [ -e "$prim/DONE" ] || { echo "missing primary cell $prim" >&2; exit 1; }
      mkdir -p "$base"
      echo "$(date -u +%FT%TZ) r$r f$k $model"
      cands=()
      for lr in $LRS; do
        c="$base/lr$lr"
        if [ ! -e "$c" ] && [ -e "$prim/lr$lr/DONE" ]; then ln -s "$(realpath "$prim/lr$lr")" "$c"; fi
        [ -e "$c/DONE" ] || train "$c" "exp/cv_finetune_r${r}_f${k}.yaml" "$model" "$seed" "$lr"
        cands+=("$c")
      done
      read -r lr run _ _ < <("$PYTHON" scripts/best_val_loss.py "${cands[@]}")
      echo "$lr" > "$base/selected_lr"; echo "$run" > "$base/selected_run"; echo self > "$base/lr_source"
      cat "$prim/selected_lr" > "$base/inherited_lr"
      if [ "$(realpath "$run")" = "$(realpath "$(cat "$prim/selected_run")")" ]; then
        for kind in $KINDS; do
          # run_cv_grid.sh marks only the cell, not its robustness evaluations: require the outputs
          [ -n "$(find "$prim/$kind" -name '*_test_outputs.csv' 2>/dev/null | head -1)" ] || { echo "missing $prim/$kind" >&2; exit 1; }
          [ -e "$base/$kind" ] || ln -s "$(realpath "$prim/$kind")" "$base/$kind"
        done
      else
        ckpt=$(best_ckpt "$run" "$seed")
        sec=$(find "$run" -name "*_valauroc.pth" | head -1)
        [ -n "$ckpt" ] && [ -n "$sec" ] || { echo "checkpoints missing in $run" >&2; exit 1; }
        evaluate "$base/robustness" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt"
        evaluate "$base/robustness_valauroc" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$sec"
        evaluate "$base/phase3" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt"
        evaluate "$base/phase3_valauroc" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$sec"
      fi
      touch "$base/DONE"
    done
  done
done
echo "$(date -u +%FT%TZ) rcp s1self worker $WORKER finished"
