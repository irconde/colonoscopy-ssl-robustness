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
# Checkpoints: SAVE_EPOCHS=100 KEEP_LAST=$S2_KEEP_LAST KEEP_EVERY=100 (plus the 15-minute saves for resuming). S2_KEEP_LAST
# is 2 (it was 1 before the power cut of 2026-12-09): with a corrupt checkpoint of a later epoch left in the folder,
# KEEP_LAST=1 would keep only that file and delete each new resume point. So during
# training the run keeps checkpoint-99/199/299.pth and its newest checkpoint; checkpoint-399.pth is always
# written (last epoch). When a run has finished, checkpoint-399.pth is verified (it loads on CPU, holds the
# model weights and epoch 399) and its SHA-256 written to <run>/checkpoint-399.sha256. Checkpoints 99, 199
# and 299 are kept unless DELETE_INTERMEDIATE=1 (default 0), which deletes that run's own
# checkpoint-99/199/299.pth after the verification (recorded in launch_record.txt). Disk guard: a run is not
# started (or resumed) when the filesystem of $PRE has less than MIN_FREE_GB (default 5) GB free.
#
#   WAVE=1 scripts/run_s2_pretrain.sh     baseline pair: SSL-Colon on GPU_COLON (default 1), ImageNet on GPU_IMNET (default 0)
#   WAVE=2 scripts/run_s2_pretrain.sh     rcp pair:      SSL-Colon on GPU_COLON (default 0), ImageNet on GPU_IMNET (default 1)
#   WAVE=all                              wave 1 then wave 2
#   WAVE=link                             after training: symbolic links in $PRETRAINED and SHA-256 in the four
#                                         model configs (replaces the PENDING placeholder); does not commit
# Resumable: a run with checkpoint-399.pth is skipped; otherwise it resumes from its newest checkpoint that loads
# (by epoch number; corrupt or truncated files are skipped and left in place).
# Variables: WAVE GPU_COLON GPU_IMNET PRE HK IN2 PYPRE PRETRAINED MIN_FREE_GB DELETE_INTERMEDIATE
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
MIN_FREE_GB=${MIN_FREE_GB:-5}
DELETE_INTERMEDIATE=${DELETE_INTERMEDIATE:-0}
S2_KEEP_LAST=${S2_KEEP_LAST:-2}
# This tree's package, not the editable install of the environment (which may point at another checkout).
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
free_gb() { df --output=avail -B1G "$1" | tail -1 | tr -d ' '; }

latest_valid() { # run: newest checkpoint (by epoch number) that loads and holds its own epoch; corrupt ones
  # (e.g. a file truncated by a power cut) are skipped, left in place and reported
  local run=$1 f ep
  for f in $(ls "$run"/ckpts/ckpts/checkpoint-*.pth 2>/dev/null | sed -E 's/.*checkpoint-([0-9]+)\.pth$/\1 &/' | sort -rn | cut -d' ' -f2-); do
    ep=$(basename "$f" .pth); ep=${ep#checkpoint-}
    if "$PYPRE" -c "import sys, torch; ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); assert int(ck['epoch']) == int(sys.argv[2]) and 'model' in ck and 'optimizer' in ck" "$f" "$ep" 2>/dev/null; then
      echo "$f"; return 0
    fi
    say "$(basename "$run"): $(basename "$f") does not load (corrupt or truncated); skipped, left in place" >&2
  done
  return 0
}

finalize() { # run: verify checkpoint-399.pth, record its SHA-256, then delete this run's checkpoint-99/199/299
  local run=$1 ck=$1/ckpts/ckpts/checkpoint-399.pth sha f
  "$PYPRE" - "$ck" <<'PY' || return 1
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert int(ck["epoch"]) == 399, ck.get("epoch")
w = ck["model"]
assert any(k.startswith("blocks.") for k in w) and "patch_embed.proj.weight" in w, "no encoder weights"
print(f"verified {sys.argv[1]}: epoch {ck['epoch']}, {len(w)} tensors")
PY
  sha=$(sha256sum "$ck" | cut -d' ' -f1)
  echo "$sha  checkpoint-399.pth" > "$run/checkpoint-399.sha256"
  say "$(basename "$run") checkpoint-399.pth verified, sha256 $sha"
  [ "$DELETE_INTERMEDIATE" = 1 ] || return 0
  for f in 99 199 299; do
    if [ -e "$run/ckpts/ckpts/checkpoint-$f.pth" ]; then
      rm "$run/ckpts/ckpts/checkpoint-$f.pth"
      echo "$(date -u +%FT%TZ) deleted checkpoint-$f.pth after verifying checkpoint-399.pth (sha256 $sha)" >> "$run/launch_record.txt"
    fi
  done
}

pretrain() { # run corpus recipe gpu; corpus "flat:<dir>" = folder of images, wrapped as <run>/corpus/images
  local run=$PRE/$1 corpus=$2 recipe=$3 gpu=$4 env
  if [ -e "$run/ckpts/ckpts/checkpoint-399.pth" ]; then
    [ -e "$run/checkpoint-399.sha256" ] || finalize "$run" || { say "$1: checkpoint-399.pth failed verification"; return 1; }
    say "$1 already complete"; return 0
  fi
  mkdir -p "$run"
  local free; free=$(free_gb "$(dirname "$run")")
  if [ "$free" -lt "$MIN_FREE_GB" ]; then say "$1 not started: ${free} GB free on $(dirname "$run") (< $MIN_FREE_GB)"; return 1; fi
  if [ "${corpus#flat:}" != "$corpus" ]; then
    mkdir -p "$run/corpus"; ln -sfn "${corpus#flat:}" "$run/corpus/images"; corpus=$run/corpus
  fi
  case $recipe in
    base) env=(NORM_PIX=0 ACCUM=2 BLR=1e-3 LR=0.001) ;;
    rcp)  env=(NORM_PIX=1 ACCUM=6 BLR=1.5e-4 LR=4.5e-4) ;;
    *) echo "unknown recipe $recipe" >&2; return 1 ;;
  esac
  local resume=""; resume=$(latest_valid "$run") || return 1
  echo "start $(date -u +%FT%TZ) commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) recipe $recipe ${env[*]} SAVE_EPOCHS=100 KEEP_LAST=$S2_KEEP_LAST KEEP_EVERY=100 seed 2 gpu $gpu corpus $corpus resume ${resume:-none} PYTHONPATH=$PYTHONPATH" >> "$run/launch_record.txt"
  say "$1 start (recipe $recipe, gpu $gpu, resume ${resume:-none})"
  env "${env[@]}" PYTHON="$PYPRE" SAVE_EPOCHS=100 KEEP_LAST=$S2_KEEP_LAST KEEP_EVERY=100 RESUME="$resume" \
    scripts/pretrain/launch_mae.sh "$corpus" 2 "$run" "$gpu" >> "$run/train.log" 2>&1
  [ -e "$run/ckpts/ckpts/checkpoint-399.pth" ] || { say "$1 ended without checkpoint-399.pth"; return 1; }
  say "$1 finished: $run/ckpts/ckpts/checkpoint-399.pth"
  finalize "$run" || { say "$1: checkpoint-399.pth failed verification; checkpoints 99/199/299 kept"; return 1; }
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
    [ "$sha" = "$(cut -d' ' -f1 "$PRE/mae_$run/checkpoint-399.sha256")" ] || { echo "$ck: SHA-256 differs from the recorded one" >&2; exit 1; }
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
