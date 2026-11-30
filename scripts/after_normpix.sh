#!/usr/bin/env bash
# Runs once both norm-pix MAE pretrainings have finished (checkpoint-399.pth present and no
# main_pretrain.py process left):
#  1. links the final checkpoints as checkpoints/pretrained/vit_b/mae_{hyperkvasir,imagenet99k}_np.pth
#     and records their SHA-256 in config/model/ssl_colon_np.yaml / ssl_imnet_99k_np.yaml (local commit);
#  2. runs the geo cross-validation grid for ssl_colon_np and ssl_imnet_99k_np (15 cells, nested
#     learning-rate selection, primary and validation-AUROC checkpoints, robustness), two workers;
#  3. runs the frozen-encoder probe for the ten encoders (one process per GPU).
# Progress in checkpoints/classification/cv/logs/after_normpix.log.
set -euo pipefail
cd "$(dirname "$0")/.."
PRE=/data/ssl4polyps/checkpoints_v3/pretrain
PY=${PYTHON:-/home/irconde/miniforge3/envs/ssl4polyp-ft/bin/python}
LOG=checkpoints/classification/cv/logs/after_normpix.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
say "waiting for the norm-pix pretrainings"
until [ -e $PRE/mae_hyperkvasir_np/ckpts/ckpts/checkpoint-399.pth ] && [ -e $PRE/mae_imagenet99k_np/ckpts/ckpts/checkpoint-399.pth ] && ! pgrep -f main_pretrain.py > /dev/null; do sleep 120; done
sleep 60
for pair in "hyperkvasir_np:mae_hyperkvasir_np:ssl_colon_np" "imagenet99k_np:mae_imagenet99k_np:ssl_imnet_99k_np"; do
  IFS=: read -r name run cfg <<< "$pair"
  ln -sfn "$PRE/$run/ckpts/ckpts/checkpoint-399.pth" "checkpoints/pretrained/vit_b/mae_${name}.pth"
  sha=$(sha256sum "$PRE/$run/ckpts/ckpts/checkpoint-399.pth" | cut -d' ' -f1)
  grep -q checkpoint_sha256 "config/model/$cfg.yaml" || sed -i "s|^  checkpoint: \(.*\)$|  checkpoint: \1\n  checkpoint_sha256: $sha|" "config/model/$cfg.yaml"
  say "$cfg checkpoint sha256 $sha"
done
git add config/model/ssl_colon_np.yaml config/model/ssl_imnet_99k_np.yaml
git commit -q -m "Record the norm-pix encoder checkpoints" || true
say "commit $(git rev-parse HEAD); starting the geo grid for the norm-pix encoders"
for w in 0 1; do
  PYTHON=$PY MODELS="ssl_colon_np ssl_imnet_99k_np" REGIMES=geo WORKER=$w NWORKERS=2 GPU=$w \
    scripts/run_cv_grid.sh >> checkpoints/classification/cv/logs/normpix_worker$w.log 2>&1 &
done
wait
say "grid finished: $(find checkpoints/classification/cv/geo -path '*_np/DONE' | wc -l) of 30 cells"
say "starting the frozen-encoder probe"
CUDA_VISIBLE_DEVICES=0 $PY scripts/probe_frozen.py --out results/cv_analysis/probe_gpu0 \
  --models sup_in1k ssl_imnet ssl_imnet_99k_s1 ssl_colon_s1 ssl_imnet_99k_np >> checkpoints/classification/cv/logs/probe_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/probe_frozen.py --out results/cv_analysis/probe_gpu1 \
  --models ssl_colon_s0 ssl_imnet_99k_s0 ssl_colon_ssl4gie sup_imnet ssl_colon_np >> checkpoints/classification/cv/logs/probe_gpu1.log 2>&1 &
wait
say "probe finished; all steps done"
