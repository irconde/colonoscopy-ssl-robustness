#!/usr/bin/env bash
# Masked grid of the s2 encoders (deviation 20, post hoc). Geo regime, the 15 cells of the primary grid, the
# viewport mask of deviation 19 (--viewport-mask $MASK after the 224 resize in train, val and test), seeds,
# early stopping, checkpoint selection and frozen thresholds as in scripts/run_cv_mask.sh. It needs no s2
# cell of the unmasked primary grid. Per cell and s2 encoder:
#   1. fine-tunes every candidate rate of LRS (0.00025 0.0005 0.001) under the mask, without optimizer state;
#   2. inherited rate: the rate selected in the primary grid for the s0 run of the arm (LR_SOURCE, as s1 in
#      run_cv_grid.sh). Kept run and its four evaluations in <OUT>/geo/r<r>/f<k>/<model>/ with the layout of
#      run_cv_mask.sh (selected_lr, selected_run, lr_source = <s0 model>, robustness, robustness_valauroc,
#      phase3, phase3_valauroc), so the analyses read it like the other encoders;
#   3. self-selected rate: the candidate with the lowest masked validation loss (scripts/best_val_loss.py).
#      Kept in <OUT>/geo/r<r>/f<k>/<model>_self/ with the same layout (lr_source = self). When it equals the
#      inherited rate its evaluations are symbolic links to those of step 2 (file dedup_of_inherited).
#   4. disk (only with PRUNE=1; default 0 keeps every file): after the evaluations of both kept rates, the model checkpoints (*.pth) of the candidate that is
#      neither the inherited nor the self-selected rate are deleted; the self-selected one is also deleted
#      when it differs from the inherited one and the filesystem of OUT has less than SELF_PRUNE_GB (8) GB
#      free. The inherited run always keeps its checkpoints. Metrics, logs, validation outputs, TensorBoard
#      curves and evaluation outputs of every candidate are kept; each pruned run gets a PRUNED file and a
#      line in <OUT>/logs/prune.log. PRUNE_VALAUROC=1 also deletes the best-validation-AUROC checkpoint of
#      the kept runs after their evaluations (off by default).
# Disk guard: no fine-tune is started while OUT has less than MIN_FREE_GB (5) GB free; the worker stops.
# Resumable (DONE markers; DONE_S2 closes a cell). A cell already finished by run_cv_mask.sh (inherited rate
# only) is reused. LINK_INTO=<dir> also links each <model> and <model>_self directory into
# <dir>/geo/r<r>/f<k>/ (so the analyses can read the s2 cells from the cv_mask tree of deviation 19).
#
#   MASK=/data/ssl4polyps/checkpoints_v3/classification/cv_mask/M_224.npy WORKER=0 NWORKERS=2 GPU=0 scripts/run_cv_mask_s2.sh &
#   MASK=... WORKER=1 NWORKERS=2 GPU=1 scripts/run_cv_mask_s2.sh
# Variables: MASK MODELS LRS REPS FOLDS PRIMARY OUT LINK_INTO REPORT_ROOT GPU WORKER NWORKERS PYTHON
#            MIN_FREE_GB PRUNE SELF_PRUNE_GB PRUNE_VALAUROC
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd -P)
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"   # this tree's package, not another editable install
PYTHON=${PYTHON:-python}
MASK=${MASK:?set MASK to the boolean 224x224 .npy}
MODELS=${MODELS:-"ssl_colon_s2 ssl_imnet_99k_s2 ssl_colon_rcp_s2 ssl_imnet_99k_rcp_s2"}
LRS=${LRS:-"0.00025 0.0005 0.001"}
REPS=${REPS:-"0 1 2"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
PRIMARY=${PRIMARY:-checkpoints/classification/cv}
OUT=${OUT:-/data/ssl4polyps/checkpoints_v3/classification/cv_mask_s2}
LINK_INTO=${LINK_INTO:-}
REPORT_ROOT=${REPORT_ROOT:-$OUT/reporting_inputs}
GPU=${GPU:-0}; WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}
SEEDS=(47 29 13)
KINDS=(robustness robustness_valauroc phase3 phase3_valauroc)
MIN_FREE_GB=${MIN_FREE_GB:-5}; SELF_PRUNE_GB=${SELF_PRUNE_GB:-8}; PRUNE_VALAUROC=${PRUNE_VALAUROC:-0}; PRUNE=${PRUNE:-0}
mkdir -p "$OUT"
declare -A LR_SOURCE=([ssl_colon_s2]=ssl_colon_s0 [ssl_imnet_99k_s2]=ssl_imnet_99k_s0 [ssl_colon_rcp_s2]=ssl_colon_rcp_s0 [ssl_imnet_99k_rcp_s2]=ssl_imnet_99k_rcp_s0)
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
TRAIN=(-m colonoscopy_ssl_robustness.classification.train_classification --roots data/roots.json)
MASK_ARGS=(--viewport-mask "$MASK")

free_gb() { df --output=avail -B1G "$OUT" | tail -1 | tr -d ' '; }
plog() { mkdir -p "$OUT/logs"; echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/logs/prune.log"; }
prune() { # run_dir pattern reason: delete the matching model checkpoints of one of our own s2 runs
  local run=$1 pat=$2 why=$3 f n=0
  while IFS= read -r -d '' f; do
    echo "$(date -u +%FT%TZ) $(stat -c %s "$f" 2>/dev/null || echo link) $f ($why)" >> "$run/PRUNED"
    rm -f "$f"; n=$((n + 1))
  done < <(find "$run" \( -type f -o -type l \) -name "$pat" -print0)
  [ "$n" -gt 0 ] && plog "pruned $n file(s) in $run: $why (free $(free_gb) GB)"
  return 0
}
train() { # out_dir exp model seed lr
  local free; free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "$(date -u +%FT%TZ) only $free GB free on $OUT (< $MIN_FREE_GB): not starting $1" >&2; exit 3; fi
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
evaluate_all() { # dir run model seed r k report_prefix
  local dir=$1 run=$2 model=$3 seed=$4 r=$5 k=$6 pre=$7 ckpt sec kind done=1
  for kind in "${KINDS[@]}"; do [ -e "$dir/$kind/DONE" ] || done=0; done
  [ "$done" = 1 ] && return 0   # (checkpoints may have been pruned after these evaluations)
  ckpt=$(best_ckpt "$run" "$seed"); sec=$(find "$run" -name "*_valauroc.pth" | head -1)
  [ -n "$ckpt" ] && [ -n "$sec" ] || { echo "checkpoints missing in $run" >&2; exit 1; }
  evaluate "$dir/robustness" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt" "$pre/robustness"
  evaluate "$dir/robustness_valauroc" "exp/cv_robustness_r${r}_f${k}.yaml" "$model" "$seed" "$sec" "$pre/robustness_valauroc"
  evaluate "$dir/phase3" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$ckpt" "$pre/phase3"
  evaluate "$dir/phase3_valauroc" "exp/cv_phase3_r${r}_f${k}.yaml" "$model" "$seed" "$sec" "$pre/phase3_valauroc"
}
link_into() { # dir r k name
  [ -n "$LINK_INTO" ] || return 0
  local dest="$LINK_INTO/geo/r$2/f$3"
  mkdir -p "$dest"
  [ "$(readlink -f "$dest/$4" 2>/dev/null)" = "$(readlink -f "$1")" ] || ln -sfn "$(readlink -f "$1")" "$dest/$4"
}

for r in $REPS; do
  seed=${SEEDS[$r]}
  for k in $FOLDS; do
    [ $(( (r * 5 + k) % NWORKERS )) -eq "$WORKER" ] || continue
    exp="exp/cv_finetune_r${r}_f${k}.yaml"
    for model in $MODELS; do
      src=${LR_SOURCE[$model]:?no LR_SOURCE for $model}
      base="$OUT/geo/r$r/f$k/$model"; self="$OUT/geo/r$r/f$k/${model}_self"
      [ -e "$base/DONE_S2" ] && continue
      sel="$PRIMARY/geo/r$r/f$k/$src/selected_lr"
      [ -e "$sel" ] || { echo "missing $sel" >&2; exit 1; }
      inh=$(cat "$sel")
      mkdir -p "$base"
      cands=()
      for lr in $LRS; do
        c="$base/lr$lr"
        if [ ! -e "$c/DONE" ]; then
          echo "$(date -u +%FT%TZ) r$r f$k $model lr=$lr"
          train "$c" "$exp" "$model" "$seed" "$lr"
        fi
        cands+=("$c")
      done
      [ -e "$base/lr$inh/DONE" ] || { echo "inherited rate $inh of $src is not among LRS ($LRS)" >&2; exit 1; }
      read -r self_lr self_run _ _ < <("$PYTHON" scripts/best_val_loss.py "${cands[@]}")
      # inherited rate (layout of run_cv_mask.sh)
      echo "$inh" > "$base/selected_lr"; echo "$base/lr$inh" > "$base/selected_run"; echo "$src" > "$base/lr_source"
      evaluate_all "$base" "$base/lr$inh" "$model" "$seed" "$r" "$k" geo
      touch "$base/DONE"
      # self-selected rate
      mkdir -p "$self"
      echo "$self_lr" > "$self/selected_lr"; echo "$self_run" > "$self/selected_run"; echo self > "$self/lr_source"
      if [ "$(readlink -f "$self_run")" = "$(readlink -f "$base/lr$inh")" ]; then
        for kind in "${KINDS[@]}"; do ln -sfn "../$model/$kind" "$self/$kind"; done
        echo "$base" > "$self/dedup_of_inherited"
      else
        rm -f "$self/dedup_of_inherited"
        for kind in "${KINDS[@]}"; do if [ -L "$self/$kind" ]; then rm "$self/$kind"; fi; done
        evaluate_all "$self" "$self_run" "$model" "$seed" "$r" "$k" geo_self
      fi
      echo "$(date -u +%FT%TZ) r$r f$k $model inherited=$inh self=$self_lr"
      touch "$self/DONE"
      # disk: both kept rates are evaluated; prune the other candidates (never the inherited run)
      inh_run=$(readlink -f "$base/lr$inh"); self_real=$(readlink -f "$self_run")
      for c in "${cands[@]}"; do
        [ "$PRUNE" = 1 ] || break
        cr=$(readlink -f "$c")
        if [ "$cr" = "$inh_run" ]; then continue; fi
        if [ "$cr" = "$self_real" ]; then
          free=$(free_gb)
          if [ "$free" -lt "$SELF_PRUNE_GB" ]; then prune "$c" "*.pth" "self-selected rate $self_lr, evaluated; only $free GB free (< $SELF_PRUNE_GB)"; fi
          continue
        fi
        prune "$c" "*.pth" "candidate rate neither inherited ($inh) nor self-selected ($self_lr)"
      done
      if [ "$PRUNE_VALAUROC" = 1 ]; then
        prune "$inh_run" "*_valauroc.pth" "PRUNE_VALAUROC=1, evaluated"
        if [ "$self_real" != "$inh_run" ]; then prune "$self_real" "*_valauroc.pth" "PRUNE_VALAUROC=1, evaluated"; fi
      fi
      link_into "$base" "$r" "$k" "$model"; link_into "$self" "$r" "$k" "${model}_self"
      touch "$base/DONE_S2"
    done
  done
done
echo "$(date -u +%FT%TZ) s2 mask worker $WORKER finished"
