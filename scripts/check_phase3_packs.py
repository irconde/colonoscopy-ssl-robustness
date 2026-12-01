#!/usr/bin/env python3
"""Integrity checks of the Phase 3 perturbation packs (docs/revision/phase3_plan.md, section 2).

For every cell: the anchor rows equal the Phase 2 rows; every row of the pack is a (frame, condition)
pair of the Phase 2 test frames; compound and filled-occluder rows carry the box and polyp coverage of
the Phase 2 black block of the same frame and severity; mucosa donors are negative frames of the
cell's training split (never a test or validation frame); motion angles lie in [0, 180). For PolypGen:
every frame has every condition and the black and mean-filled boxes of a severity coincide.
Exit status 1 on any failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PACKS = ROOT / "data_packs"
ANCHORS = ["clean", "blur_sigma_1p0", "jpeg_q_50", "occ_a0p10"]


def check_cell(r: int, k: int) -> list[str]:
    errors = []
    p2 = pd.read_csv(PACKS / f"sun_cv5_r{r}_f{k}_perturb" / "test.csv", dtype=str, keep_default_na=False)
    p3 = pd.read_csv(PACKS / f"sun_cv5_r{r}_f{k}_perturb3" / "test.csv", dtype=str, keep_default_na=False)
    train = pd.read_csv(PACKS / f"sun_cv5_r{r}_f{k}" / "train.csv", dtype=str, keep_default_na=False)
    others = pd.concat([pd.read_csv(PACKS / f"sun_cv5_r{r}_f{k}" / f"{s}.csv", dtype=str) for s in ("val", "test")])
    key = ["frame_id", "perturbation_id"]
    if p3.duplicated(key).any():
        errors.append("duplicate (frame, condition) rows")
    frames = set(p2.loc[p2.perturbation_id == "clean", "frame_id"])
    if set(p3.frame_id) != frames:
        errors.append("test frames differ from Phase 2")
    if (p3.groupby("perturbation_id").size() != len(frames)).any():
        errors.append("a condition misses frames")
    cols = [c for c in p2.columns if c in p3.columns and c not in key]
    a3 = p3[p3.perturbation_id.isin(ANCHORS)].set_index(key)[cols].sort_index()
    a2 = p2[p2.perturbation_id.isin(ANCHORS)].set_index(key)[cols].sort_index()
    if not a3.equals(a2):
        errors.append("anchor rows differ from Phase 2")
    p2i = p2.set_index(key)
    for pid, src in [("cmp_blur1p0_occ0p10", "occ_a0p10")] + [
        (f"occfill_{f}_a{t}", f"occ_a{t}") for f in ("mean", "mucosa") for t in ("0p05", "0p10", "0p20")
    ]:
        rows = p3[p3.perturbation_id == pid].set_index("frame_id")
        ref = p2i.xs(src, level="perturbation_id").loc[rows.index]
        if not (rows.occlusion_box.values == ref.occlusion_box.values).all():
            errors.append(f"{pid}: box differs from {src}")
        if not (rows.polyp_coverage.values == ref.polyp_coverage.values).all():
            errors.append(f"{pid}: coverage differs from {src}")
    donors = p3.loc[p3.perturbation_id.str.startswith("occfill_mucosa"), "fill_source_path"]
    neg_train = set(train.loc[train.label == "0", "frame_path"])
    if not donors.isin(neg_train).all():
        errors.append("mucosa donor outside the negative training frames")
    if donors.isin(set(others.frame_path)).any():
        errors.append("mucosa donor is a validation or test frame")
    angles = p3.loc[p3.perturbation_id.str.startswith("motion"), "motion_angle"].astype(float)
    if not ((angles >= 0) & (angles < 180)).all():
        errors.append("motion angle out of range")
    return errors


def check_polypgen() -> list[str]:
    p = pd.read_csv(PACKS / "polypgen_ext_perturb3" / "test.csv", dtype=str, keep_default_na=False)
    errors = []
    if (p.groupby("perturbation_id").size() != p.frame_id.nunique()).any():
        errors.append("polypgen: a condition misses frames")
    for t in ("0p05", "0p10", "0p20"):
        a = p[p.perturbation_id == f"occ_a{t}"].set_index("frame_id").occlusion_box
        b = p[p.perturbation_id == f"occfill_mean_a{t}"].set_index("frame_id").occlusion_box.loc[a.index]
        if not (a.values == b.values).all():
            errors.append(f"polypgen: boxes of occ_a{t} and occfill_mean_a{t} differ")
    return errors


def main() -> int:
    failed = False
    for r in range(3):
        for k in range(5):
            errs = check_cell(r, k)
            print(f"r{r} f{k}: {'ok' if not errs else '; '.join(errs)}")
            failed |= bool(errs)
    errs = check_polypgen()
    print(f"polypgen: {'ok' if not errs else '; '.join(errs)}")
    return 1 if failed or errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
