#!/usr/bin/env bash
# Controlled recipe experiment of Phase 3 (docs/revision/phase3_plan.md, section 7).
#  1. Four MAE pretrainings with the SSL4GIE arguments (NORM_PIX=1 ACCUM=6 BLR=1.5e-4 LR=4.5e-4), two at
#     a time (one per GPU): HyperKvasir seeds 0 and 1; ImageNet-99k subset 99417 / seed 0 and subset 29 /
#     seed 1. Runs that already have checkpoint-399.pth are skipped; RESUME picks up the newest checkpoint.
#  2. Links the final checkpoints, records their SHA-256 in the model configs, commits locally.
#  3. Geo cross-validation grid for the four encoders (nested learning-rate selection, both checkpoints,
#     Phase 2 robustness battery), two workers.
#  4. Phase 3 evaluation (SUN Phase 3 packs and PolypGen) for the four encoders, two workers.
# Progress in checkpoints/classification/cv/logs/recipe.log.
set -euo pipefail
cd "$(dirname "$0")/.."
PRE=${PRE:-/data/ssl4polyps/checkpoints_v3/pretrain}
PYPRE=${PYPRE:-/home/irconde/miniforge3/envs/ssl4polyp-pretrain/bin/python}
PYFT=${PYFT:-/home/irconde/miniforge3/envs/ssl4polyp-ft/bin/python}
HK=${HK:-/home/irconde/workspace/data/hyperkvasir-unlabeled-r}
IN0=${IN0:-/home/irconde/workspace/data/imagenet_matched_99417}
IN1=${IN1:-/home/irconde/workspace/data/imagenet_matched_99417_s29}
LOG=checkpoints/classification/cv/logs/recipe.log
MODELS="ssl_colon_rcp_s0 ssl_imnet_99k_rcp_s0 ssl_colon_rcp_s1 ssl_imnet_99k_rcp_s1"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

pretrain() { # run corpus seed gpu: corpus is an ImageFolder root (class subfolders) or "flat:<dir>" for a
  # folder of images, which is wrapped as <run>/corpus/images like the norm-pix HyperKvasir run
  local run=$PRE/$1 corpus=$2 seed=$3 gpu=$4
  [ -e "$run/ckpts/ckpts/checkpoint-399.pth" ] && { say "$1 already complete"; return 0; }
  mkdir -p "$run"
  if [ "${corpus#flat:}" != "$corpus" ]; then
    mkdir -p "$run/corpus"; ln -sfn "${corpus#flat:}" "$run/corpus/images"; corpus=$run/corpus
  fi
  local resume=""; resume=$(ls -t "$run"/ckpts/ckpts/checkpoint-*.pth 2>/dev/null | head -1 || true)
  echo "start $(date -u +%FT%TZ) commit $(git rev-parse HEAD) NORM_PIX=1 ACCUM=6 BLR=1.5e-4 LR=4.5e-4 seed $seed gpu $gpu corpus $corpus resume ${resume:-none}" >> "$run/launch_record.txt"
  PYTHON=$PYPRE NORM_PIX=1 ACCUM=6 BLR=1.5e-4 LR=4.5e-4 RESUME=$resume \
    scripts/pretrain/launch_mae.sh "$corpus" "$seed" "$run" "$gpu" >> "$run/train.log" 2>&1
  say "$1 finished: $(ls "$run"/ckpts/ckpts/checkpoint-399.pth)"
}

say "recipe experiment: wave 1"
pretrain mae_hyperkvasir_rcp_s0 "flat:$HK" 0 0 & pretrain mae_imagenet99k_rcp_s0 "$IN0" 0 1 & wait
say "wave 2"
pretrain mae_hyperkvasir_rcp_s1 "flat:$HK" 1 0 & pretrain mae_imagenet99k_rcp_s1 "$IN1" 1 1 & wait

for pair in hyperkvasir_rcp_s0:ssl_colon_rcp_s0 hyperkvasir_rcp_s1:ssl_colon_rcp_s1 imagenet99k_rcp_s0:ssl_imnet_99k_rcp_s0 imagenet99k_rcp_s1:ssl_imnet_99k_rcp_s1; do
  IFS=: read -r name cfg <<< "$pair"
  ck=$PRE/mae_$name/ckpts/ckpts/checkpoint-399.pth
  ln -sfn "$ck" "checkpoints/pretrained/vit_b/mae_${name}.pth"
  sha=$(sha256sum "$ck" | cut -d' ' -f1)
  grep -q checkpoint_sha256 "config/model/$cfg.yaml" || sed -i "s|^  checkpoint: \(.*\)$|  checkpoint: \1\n  checkpoint_sha256: $sha|" "config/model/$cfg.yaml"
  say "$cfg sha256 $sha"
done
"$PYFT" scripts/make_cv_configs.py > /dev/null
"$PYFT" scripts/make_phase3_configs.py > /dev/null
git add config/model/ssl_*_rcp_s*.yaml config/exp config/data
git commit -q -m "Record the recipe-experiment encoder checkpoints" || true
say "commit $(git rev-parse HEAD); geo grid for $MODELS"
for w in 0 1; do
  PYTHON=$PYFT MODELS="$MODELS" REGIMES=geo WORKER=$w NWORKERS=2 GPU=$w \
    scripts/run_cv_grid.sh >> checkpoints/classification/cv/logs/recipe_grid_worker$w.log 2>&1 &
done
wait
say "grid finished: $(ls -d checkpoints/classification/cv/geo/r*/f*/ssl_*_rcp_s*/DONE | wc -l) of 60 cells"
for w in 0 1; do
  PYTHON=$PYFT MODELS="$MODELS" REGIMES=geo WORKER=$w NWORKERS=2 GPU=$w \
    scripts/run_phase3_eval.sh >> checkpoints/classification/cv/logs/recipe_phase3_worker$w.log 2>&1 &
done
wait
say "phase 3 evaluation finished; all steps done"
