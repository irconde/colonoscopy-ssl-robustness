#!/usr/bin/env bash
# Rebuild the recording-grouped cross-validation packs (3 partitions x 5 folds) and their
# perturbation packs with polyp-db-analysis (`polypdb` CLI on PATH, or POLYPDB="python -m polypdb.cli").
# Usage: scripts/build_cv_packs.sh SUN_ROOT [OUT_DIR=data_packs]
# The perturbation CSVs are not versioned; their SHA-256 is in each *_perturb/manifest.yaml.
set -euo pipefail
SUN_ROOT=$1; OUT=${2:-data_packs}
POLYPDB=${POLYPDB:-polypdb}
for spec in "0 47" "1 29" "2 13"; do
  set -- $spec
  $POLYPDB sun folds --root "$SUN_ROOT" --out "$OUT/sun_cv5_r$1" --partition-seed "$2" --frame-seed 47 --frames-per-case 33 --k 5
  for f in 0 1 2 3 4; do
    $POLYPDB sun perturb --pack "$OUT/sun_cv5_r$1_f$f" --out "$OUT/sun_cv5_r$1_f${f}_perturb" --rng-master-seed 47 --occlusion-avoid
  done
done
