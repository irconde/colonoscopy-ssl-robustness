#!/usr/bin/env bash
# Fine-tuning protocol sensitivity analysis (docs/revision/sensitivity_protocol.md, deviation 17).
# Post hoc, raised in internal review. Geo regime, the 15 cells of the primary grid, the encoders of the
# primary contrasts only. Selection rule, early stopping, seeds and evaluation as in run_cv_grid.sh.
#
# ARM=sa  grid extension: the primary protocol with candidate rates 1e-4 and 5e-5 added. Selection
#         is among the five rates; the three primary candidates are reused from $PRIMARY. When the
#         selected run is the primary selected run, its evaluations are linked, not repeated.
# ARM=sb  standard protocol: layer-wise lr decay 0.65, drop path 0.1, AugReg input statistics for
#         SUP-IN1k (model key sup_in1k_n05), candidate rates 1e-4, 2.5e-4, 5e-4.
# VIEWPORT_MASK=<M_224.npy> applies the common viewport mask (deviation 19) to training and to every
# evaluation; the primary grid is then the masked grid, which kept only the selected rate per cell, so
# S-a trains all five rates itself (REUSE=0, the default when VIEWPORT_MASK is set).
# EXTEND_<model>="<lr> ..." adds candidates for one encoder (boundary rule of the plan); rerun with
# RESELECT=1 to recompute the selection of finished cells (evaluations are redone only if it changes).
# S1_SELF=1 (after the main batch of the arm): the s1 runs select their own rate among the candidates of
# the arm, as the s0 runs do, instead of inheriting the rate of s0. Only the two s1 encoders are run, into
# $OUT (default <arm>_s1self). The run at the inherited rate, already trained in $SRC_ARM (default the
# arm's main output), is linked, not retrained; when it is selected, its evaluations are linked too.
#
#   ARM=sb WORKER=0 NWORKERS=2 GPU=0 scripts/run_sensitivity_protocol.sh & ARM=sb WORKER=1 NWORKERS=2 GPU=1 ...
# Variables: ARM REPS FOLDS PRIMARY OUT GPU WORKER NWORKERS PYTHON RESELECT REUSE VIEWPORT_MASK EXTEND_<model>
#            S1_SELF SRC_ARM
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
ARM=${ARM:?set ARM=sa or ARM=sb}
REPS=${REPS:-"0 1 2"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
PRIMARY=${PRIMARY:-checkpoints/classification/cv}
S1_SELF=${S1_SELF:-0}
SRC_ARM=${SRC_ARM:-checkpoints/classification/cv_sensitivity/$ARM}
if [ "$S1_SELF" = 1 ]; then OUT=${OUT:-checkpoints/classification/cv_sensitivity/${ARM}_s1self}
else OUT=${OUT:-checkpoints/classification/cv_sensitivity/$ARM}; fi
GPU=${GPU:-0}; WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}
RESELECT=${RESELECT:-0}
VIEWPORT_MASK=${VIEWPORT_MASK:-}
if [ -n "$VIEWPORT_MASK" ]; then REUSE=${REUSE:-0}; MASK=(--viewport-mask "$VIEWPORT_MASK"); else REUSE=${REUSE:-1}; MASK=(); fi
SEEDS=(47 29 13)
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
TRAIN=(-m colonoscopy_ssl_robustness.classification.train_classification --roots data/roots.json)

# Self-selecting encoders first: the s1 runs reuse the rate selected for s0 in the same cell.
MODELS="sup_in1k ssl_imnet_99k_s0 ssl_colon_s0 ssl_imnet_99k_s1 ssl_colon_s1"
declare -A LR_SOURCE=([ssl_colon_s1]=ssl_colon_s0 [ssl_imnet_99k_s1]=ssl_imnet_99k_s0)
declare -A KEY=()
case "$ARM" in
  sa) LRS="0.0001 5e-05"; [ "$REUSE" = 1 ] || LRS="0.00025 0.0005 0.001 0.0001 5e-05"
      OPTS=(--override save_optimizer_state=false) ;;
  sb) LRS="0.0001 0.00025 0.0005"; KEY[sup_in1k]=sup_in1k_n05
      OPTS=(--override layer_decay=0.65 --override drop_path=0.1 --override save_optimizer_state=false) ;;
  *) echo "unknown ARM $ARM" >&2; exit 2 ;;
esac
if [ "$S1_SELF" = 1 ]; then
  [ "$REUSE" = 1 ] && { echo "S1_SELF=1 needs REUSE=0 (all candidates trained in the arm)" >&2; exit 2; }
  [ "$(realpath -m "$OUT")" != "$(realpath -m "$SRC_ARM")" ] || { echo "S1_SELF=1 must not write into SRC_ARM" >&2; exit 2; }
  MODELS="ssl_imnet_99k_s1 ssl_colon_s1"; LR_SOURCE=()
fi
key() { echo "${KEY[$1]:-$1}"; }
extra_lrs() { local v="EXTEND_$1"; echo "${!v:-}"; }

train() { # out_dir exp model seed lr
  local out=$1 exp=$2 model=$3 seed=$4 lr=$5
  rm -rf "$out"; mkdir -p "$out"   # never resume: checkpoints carry no optimizer state
  "$PYTHON" "${TRAIN[@]}" --exp-config "$exp" --model-key "$(key "$model")" --seed "$seed" \
    --override augmentation=geo --override "lr=$lr" "${OPTS[@]}" --secondary-selection val_auroc \
    "${MASK[@]}" --skip-test-eval --output-dir "$out" > "$out.log" 2>&1
  touch "$out/DONE"
}
evaluate() { # out_dir exp model seed parent_ckpt
  rm -rf "$1"; mkdir -p "$1"
  "$PYTHON" "${TRAIN[@]}" --exp-config "$2" --model-key "$(key "$3")" --seed "$4" --parent-checkpoint "$5" \
    "${MASK[@]}" --output-dir "$1" > "$1.log" 2>&1
  touch "$1/DONE"
}
best_ckpt() { find "$1" -name "*_SUN*_s${2}.pth" -o -name "*_s${2}.pth" | grep -v valauroc | head -1; }
KINDS="robustness robustness_valauroc phase3 phase3_valauroc"

for r in $REPS; do
  seed=${SEEDS[$r]}
  for k in $FOLDS; do
    [ $(( (r * 5 + k) % NWORKERS )) -eq "$WORKER" ] || continue
    exp="exp/cv_finetune_r${r}_f${k}.yaml"
    for model in $MODELS; do
      base="$OUT/geo/r$r/f$k/$model"
      prim="$PRIMARY/geo/r$r/f$k/$model"
      [ -e "$base/DONE" ] && [ "$RESELECT" != 1 ] && continue
      mkdir -p "$base"
      echo "$(date -u +%FT%TZ) $ARM r$r f$k $model"
      if [ -z "${LR_SOURCE[$model]:-}" ]; then
        cands=()
        if [ "$ARM" = sa ] && [ "$REUSE" = 1 ]; then
          for lr in 0.00025 0.0005 0.001; do
            [ -e "$prim/lr$lr/DONE" ] || { echo "missing primary candidate $prim/lr$lr" >&2; exit 1; }
            cands+=("$prim/lr$lr")
          done
        fi
        for lr in $LRS $(extra_lrs "$model"); do
          c="$base/lr$lr"
          src="$SRC_ARM/geo/r$r/f$k/$model/lr$lr"
          if [ "$S1_SELF" = 1 ] && [ ! -e "$c" ] && [ -e "$src/DONE" ]; then ln -s "$(realpath "$src")" "$c"; fi
          [ -e "$c/DONE" ] || train "$c" "$exp" "$model" "$seed" "$lr"
          cands+=("$c")
        done
        read -r lr run _ _ < <("$PYTHON" scripts/best_val_loss.py "${cands[@]}")
        [ "$S1_SELF" = 1 ] && echo self > "$base/lr_source"
      else
        sel="$OUT/geo/r$r/f$k/${LR_SOURCE[$model]}/selected_lr"
        [ -e "$sel" ] || { echo "missing $sel (same worker must run the s0 encoder first)" >&2; exit 1; }
        lr=$(cat "$sel")
        run="$base/lr$lr"
        if [ "$ARM" = sa ] && [ "$REUSE" = 1 ] && [ -e "$prim/lr$lr/DONE" ]; then
          run="$prim/lr$lr"
        elif [ ! -e "$run/DONE" ]; then
          train "$run" "$exp" "$model" "$seed" "$lr"
        fi
        echo "${LR_SOURCE[$model]}" > "$base/lr_source"
      fi
      echo "$lr" > "$base/selected_lr"; echo "$run" > "$base/selected_run"
      # Evaluations belong to one selected run; a changed selection invalidates them.
      if [ "$(cat "$base/eval_run" 2>/dev/null)" != "$run" ]; then
        for kind in $KINDS; do rm -rf "${base:?}/$kind" "$base/$kind.log"; done
        echo "$run" > "$base/eval_run"
      fi
      srcbase="$SRC_ARM/geo/r$r/f$k/$model"
      if [ "$ARM" = sa ] && [ "$REUSE" = 1 ] && [ "$run" = "$(cat "$prim/selected_run")" ]; then
        for kind in $KINDS; do
          [ -e "$base/$kind" ] || ln -s "$(realpath "$prim/$kind")" "$base/$kind"
        done
      elif [ "$S1_SELF" = 1 ] && [ -e "$srcbase/DONE" ] && [ "$(realpath "$run")" = "$(realpath "$(cat "$srcbase/selected_run")")" ]; then
        for kind in $KINDS; do
          [ -e "$srcbase/$kind/DONE" ] || { echo "missing $srcbase/$kind" >&2; exit 1; }
          [ -e "$base/$kind" ] || ln -s "$(realpath "$srcbase/$kind")" "$base/$kind"
        done
      else
        ckpt=$(best_ckpt "$run" "$seed")
        sec=$(find "$run" -name "*_valauroc.pth" | head -1)
        [ -n "$ckpt" ] && [ -n "$sec" ] || { echo "checkpoints missing in $run" >&2; exit 1; }
        [ -e "$base/robustness/DONE" ] || evaluate "$base/robustness" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt"
        [ -e "$base/robustness_valauroc/DONE" ] || evaluate "$base/robustness_valauroc" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$sec"
        [ -e "$base/phase3/DONE" ] || evaluate "$base/phase3" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt"
        [ -e "$base/phase3_valauroc/DONE" ] || evaluate "$base/phase3_valauroc" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$sec"
      fi
      touch "$base/DONE"
    done
  done
done
echo "$(date -u +%FT%TZ) $ARM worker $WORKER finished"
