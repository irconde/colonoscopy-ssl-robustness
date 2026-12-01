#!/usr/bin/env bash
# Phase 3 perturbation packs (docs/revision/phase3_plan.md) with polyp-db-analysis, branch revision/phase3
# (`polypdb` CLI on PATH, or POLYPDB="python -m polypdb.cli"). Requires the Phase 2 fold and perturbation
# packs and data_packs/polypgen_clean_test_extended.
# Usage: scripts/build_phase3_packs.sh [OUT_DIR=data_packs]
set -euo pipefail
OUT=${1:-data_packs}
POLYPDB=${POLYPDB:-polypdb}
for r in 0 1 2; do
  for k in 0 1 2 3 4; do
    $POLYPDB sun perturb3 --phase2-pack "$OUT/sun_cv5_r${r}_f${k}_perturb" --fold-pack "$OUT/sun_cv5_r${r}_f${k}" \
      --out "$OUT/sun_cv5_r${r}_f${k}_perturb3" --rng-master-seed 47
  done
done
$POLYPDB sun external-perturb3 --pack "$OUT/polypgen_clean_test_extended" --out "$OUT/polypgen_ext_perturb3" --rng-master-seed 47
