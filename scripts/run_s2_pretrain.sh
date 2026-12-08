#!/usr/bin/env bash
# Third MAE pretraining run (s2) of the four SSL arms (deviation 20, post hoc). Seed 2 for every run.
#   baseline recipe (as s0/s1, docs/revision/mae_runs.md): batch 128 x accum_iter 2, blr = lr = 1e-3,
#     pixel loss, 400 epochs, warm-up 40, weight decay 0.05, mask ratio 0.75
#     mae_sslcolon_r_s2      HyperKvasir-unlabelled (artefact-cleaned)        -> config ssl_colon_s2
#     mae_imnet_matched_s2   ImageNet-1k subset of subset seed 2             -> config ssl_imnet_99k_s2
#   SSL4GIE recipe (as the rcp runs of scripts/run_recipe_experiment.sh): NORM_PIX=1 ACCUM=6 BLR=1.5e-4 LR=4.5e-4
#     mae_hyperkvasir_rcp_s2 HyperKvasir-unlabelled                           -> config ssl_colon_rcp_s2
#     mae_imagenet99k_rcp_s2 ImageNet-1k subset of subset seed 2             -> config ssl_imnet_99k_rcp_s2
# The ImageNet subset (scripts/make_imagenet_subset.py --seed 2, list data/mae_lists/imagenet_99k_seed2.txt) is
# shared by the two ImageNet runs. Every run goes through scripts/pretrain/launch_mae.sh (the s0/s1 baseline
# runs used the per-run launch.sh of the original code; the logged arguments are the same).
# Checkpoints: SAVE_EPOCHS=100 KEEP_LAST=1 KEEP_EVERY=100 (plus the 15-minute saves for resuming), so the
# run directory ends with checkpoint-99/199/299/399.pth; checkpoint-399.pth is always written (last epoch).
#
#   WAVE=1 scripts/run_s2_pretrain.sh     baseline pair: SSL-Colon on GPU_COLON (default 1), ImageNet on GPU_IMNET (default 0)
#   WAVE=2 scripts/run_s2_pretrain.sh     rcp pair:      SSL-Colon on GPU_COLON (default 0), ImageNet on GPU_IMNET (default 1)
#   WAVE=all                              wave 1 then wave 2
#   WAVE=link                             after training: symbolic links in $PRETRAINED and SHA-256 in the four
#                                         model configs (replaces the PENDING placeholder); does not commit
# Resumable: a run with checkpoint-399.pth is skipped; otherwise it resumes from its newest checkpoint.
# Variables: WAVE GPU_COLON GPU_IMNET PRE HK IN2 PYPRE PRETRAINED
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd -P)
WAVE=${WAVE:?set WAVE to 1, 2, all or link}
PRE=${PRE:-/data/ssl4polyps/checkpoints_v3/pretrain}
PYPRE=${PYPRE:-/home/irconde/miniforge3/envs/ssl4polyp-pretrain/bin/python}
HK=${HK:-/home/irconde/workspace/data/hyperkvasir-unlabeled-r}
IN2=${IN2:-/home/irconde/workspace/data/imagenet_matched_99417_s2}
PRETRAINED=${PRETRAINED:-checkpoints/pretrained/vit_b}
LOG=$PRE/s2_pretrain.log
# This tree's package, not the editable install of the environment (which may point at another checkout).
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

pretrain() { # run corpus recipe gpu; corpus "flat:<dir>" = folder of images, wrapped as <run>/corpus/images
  local run=$PRE/$1 corpus=$2 recipe=$3 gpu=$4 env
  [ -e "$run/ckpts/ckpts/checkpoint-399.pth" ] && { say "$1 already complete"; return 0; }
  mkdir -p "$run"
  if [ "${corpus#flat:}" != "$corpus" ]; then
    mkdir -p "$run/corpus"; ln -sfn "${corpus#flat:}" "$run/corpus/images"; corpus=$run/corpus
  fi
  case $recipe in
    base) env=(NORM_PIX=0 ACCUM=2 BLR=1e-3 LR=0.001) ;;
    rcp)  env=(NORM_PIX=1 ACCUM=6 BLR=1.5e-4 LR=4.5e-4) ;;
    *) echo "unknown recipe $recipe" >&2; return 1 ;;
  esac
  local resume=""; resume=$(ls -t "$run"/ckpts/ckpts/checkpoint-*.pth 2>/dev/null | head -1 || true)
  echo "start $(date -u +%FT%TZ) commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) recipe $recipe ${env[*]} SAVE_EPOCHS=100 KEEP_LAST=1 KEEP_EVERY=100 seed 2 gpu $gpu corpus $corpus resume ${resume:-none} PYTHONPATH=$PYTHONPATH" >> "$run/launch_record.txt"
  say "$1 start (recipe $recipe, gpu $gpu, resume ${resume:-none})"
  env "${env[@]}" PYTHON="$PYPRE" SAVE_EPOCHS=100 KEEP_LAST=1 KEEP_EVERY=100 RESUME="$resume" \
    scripts/pretrain/launch_mae.sh "$corpus" 2 "$run" "$gpu" >> "$run/train.log" 2>&1
  [ -e "$run/ckpts/ckpts/checkpoint-399.pth" ] || { say "$1 ended without checkpoint-399.pth"; return 1; }
  say "$1 finished: $run/ckpts/ckpts/checkpoint-399.pth"
}

wave1() {
  pretrain mae_sslcolon_r_s2 "flat:$HK" base "${GPU_COLON:-1}" & local a=$!
  pretrain mae_imnet_matched_s2 "$IN2" base "${GPU_IMNET:-0}" & local b=$!
  local rc=0; wait $a || rc=1; wait $b || rc=1; return $rc
}
wave2() {
  pretrain mae_hyperkvasir_rcp_s2 "flat:$HK" rcp "${GPU_COLON:-0}" & local a=$!
  pretrain mae_imagenet99k_rcp_s2 "$IN2" rcp "${GPU_IMNET:-1}" & local b=$!
  local rc=0; wait $a || rc=1; wait $b || rc=1; return $rc
}
link() {
  local pair name cfg ck sha
  mkdir -p "$PRETRAINED"
  for pair in sslcolon_r_s2:hyperkvasir_s2:ssl_colon_s2 imnet_matched_s2:imagenet99k_s2:ssl_imnet_99k_s2 \
              hyperkvasir_rcp_s2:hyperkvasir_rcp_s2:ssl_colon_rcp_s2 imagenet99k_rcp_s2:imagenet99k_rcp_s2:ssl_imnet_99k_rcp_s2; do
    IFS=: read -r run name cfg <<< "$pair"
    ck=$PRE/mae_$run/ckpts/ckpts/checkpoint-399.pth
    [ -e "$ck" ] || { echo "missing $ck" >&2; exit 1; }
    ln -sfn "$ck" "$PRETRAINED/mae_$name.pth"
    sha=$(sha256sum "$ck" | cut -d' ' -f1)
    sed -i "s|^  checkpoint_sha256: PENDING_S2_PRETRAINING$|  checkpoint_sha256: $sha|" "config/model/$cfg.yaml"
    grep -q "checkpoint_sha256: $sha" "config/model/$cfg.yaml" || { echo "config/model/$cfg.yaml: sha256 not recorded" >&2; exit 1; }
    say "$cfg sha256 $sha"
  done
  echo "Review and commit config/model/ssl_*_s2.yaml."
}

case $WAVE in
  1) say "s2 wave 1 (baseline)"; wave1 ;;
  2) say "s2 wave 2 (rcp)"; wave2 ;;
  all) say "s2 wave 1 (baseline)"; wave1; say "s2 wave 2 (rcp)"; wave2 ;;
  link) link ;;
  *) echo "WAVE must be 1, 2, all or link" >&2; exit 2 ;;
esac
