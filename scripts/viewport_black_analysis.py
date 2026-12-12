#!/usr/bin/env python3
"""Viewport-mask analysis, step 2 (deviation 19, post hoc): class separation by the black viewport fraction.

Reads frames.csv and pack_membership_long.csv written by scripts/viewport_black_measure.py in --dir and writes
to the same folder:

  viewport_black_by_class.csv  black viewport fraction by class (mean, SD, range) and its AUROC for every frame
                               used, the cross-validation folds pooled over the 15 cells and the submitted split
  class_distribution.csv       every measure by class, pack and split
  per_case_source.csv          per SUN case or negative video (constancy within a video)
  within_case_constancy.csv    share of the variance between cases
  auroc.csv                    AUROC of each measure as a score for the positive class (recording-clustered
                               bootstrap CI for the frame level over all frames)
  class_ranges.csv             class ranges of each measure
  mean_black_mask_neg_pos_diff.png
  rotation_corners.csv, rotation_sample_frames.csv
                               black corners added by the training rotation (geo and full regimes) per class
  occlusion_rows.csv, occlusion_vs_class_black.csv
                               black fraction after the black occlusion block of the Phase 2 packs

  python scripts/viewport_black_analysis.py --dir <dir> [--roots data/roots.json] [--workers 32]
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms as T

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--dir", required=True, help="folder with the outputs of viewport_black_measure.py")
_ap.add_argument("--roots", default=os.path.join(REPO, "data", "roots.json"))
_ap.add_argument("--workers", type=int, default=32)
ARGS = _ap.parse_args()
OUT = ARGS.dir
with open(ARGS.roots) as _fh:
    ROOT = json.load(_fh)["sun"]
PACKS = os.path.join(REPO, "data_packs")

d = pd.read_csv(f"{OUT}/frames.csv", low_memory=False)
mem = pd.read_csv(f"{OUT}/pack_membership_long.csv", low_memory=False)
MEAS = [f"{p}_{m}" for p in ("disk", "r224") for m in ("pad_frac", "black10_frac", "black20_frac", "border_black_frac")]
PACK_NAMES = sorted(mem.pack.unique())

# ---------------------------------------------------------------- class distributions
def describe(df, scope, split):
    rows = []
    for lab, g in df.groupby("label"):
        for m in MEAS:
            v = g[m].to_numpy()
            rows.append(dict(scope=scope, split=split, label=int(lab), measure=m, n_frames=len(v),
                             mean=v.mean(), sd=v.std(ddof=1), median=np.median(v),
                             q25=np.percentile(v, 25), q75=np.percentile(v, 75), iqr=np.percentile(v, 75) - np.percentile(v, 25),
                             min=v.min(), max=v.max(),
                             pct_pad_gt0=100.0 * (g[m.split("_")[0] + "_pad_frac"] > 0).mean()))
    return rows

rows = describe(d, "all_unique_frames", "all")
for pack in PACK_NAMES:
    for split in ("train", "val", "test"):
        fp = mem[(mem.pack == pack) & (mem.split == split)].frame_path
        rows += describe(d[d.frame_path.isin(fp)], pack, split)
dist = pd.DataFrame(rows)
dist.to_csv(f"{OUT}/class_distribution.csv", index=False)

# ---------------------------------------------------------------- per video / case
agg = {}
for m in MEAS:
    agg[m + "_mean"] = (m, "mean"); agg[m + "_sd"] = (m, "std"); agg[m + "_min"] = (m, "min"); agg[m + "_max"] = (m, "max")
pc = d.groupby(["label", "source_case_id"]).agg(n_frames=("frame_path", "size"), recording_id=("recording_id", "first"),
                                                 n_frames_pad_gt0=("disk_pad_frac", lambda s: int((s > 0).sum())), **agg).reset_index()
pc.to_csv(f"{OUT}/per_case_source.csv", index=False)
# within-video constancy: ratio of within-case variance to total variance (ICC-like)
const = []
for m in MEAS:
    tot = d[m].var()
    within = d.groupby("source_case_id")[m].var().mean() if tot > 0 else np.nan
    const.append(dict(measure=m, total_var=tot, mean_within_case_var=within,
                      share_between_case=(1 - within / tot) if tot > 0 else np.nan))
pd.DataFrame(const).to_csv(f"{OUT}/within_case_constancy.csv", index=False)

# ---------------------------------------------------------------- AUROCs
def auc_row(y, s, **kw):
    if len(np.unique(y)) < 2:
        return dict(kw, auc_higher_is_pos=np.nan, auc_best=np.nan, direction="n/a", n=len(y))
    a = roc_auc_score(y, s)
    return dict(kw, n=len(y), n_pos=int(np.sum(y)), n_neg=int(len(y) - np.sum(y)), auc_higher_is_pos=a,
                auc_best=max(a, 1 - a), direction="higher->positive" if a > 0.5 else ("higher->negative" if a < 0.5 else "none"))

ar = []
for m in MEAS:
    ar.append(auc_row(d.label, d[m], scope="all_unique_frames", split="all", level="frame", measure=m))
    cm = d.groupby("source_case_id").agg(y=("label", "first"), s=(m, "mean"))
    ar.append(auc_row(cm.y, cm.s, scope="all_unique_frames", split="all", level="case(source video/case)", measure=m))
    for pack in PACK_NAMES:
        for split in ("train", "val", "test"):
            sub = mem[(mem.pack == pack) & (mem.split == split)][["frame_path", "case_id", "label"]].merge(d[["frame_path", m]], on="frame_path")
            ar.append(auc_row(sub.label, sub[m], scope=pack, split=split, level="frame", measure=m))
            c = sub.groupby("case_id").agg(y=("label", "first"), s=(m, "mean"))
            ar.append(auc_row(c.y, c.s, scope=pack, split=split, level="case(pack case_id)", measure=m))
auc = pd.DataFrame(ar)

# cluster bootstrap by recording, overall frame level
rng = np.random.default_rng(47)
recs = d.recording_id.unique()
idx_by_rec = {r: np.flatnonzero(d.recording_id.to_numpy() == r) for r in recs}
ci = {}
for m in MEAS:
    y = d.label.to_numpy(); s = d[m].to_numpy(); vals = []
    for _ in range(1000):
        pick = rng.choice(recs, size=len(recs), replace=True)
        ix = np.concatenate([idx_by_rec[r] for r in pick])
        if len(np.unique(y[ix])) < 2:
            continue
        vals.append(roc_auc_score(y[ix], s[ix]))
    vals = np.array(vals)
    ci[m] = (np.percentile(vals, 2.5), np.percentile(vals, 97.5), len(vals))
auc["boot_ci_lo"] = np.nan; auc["boot_ci_hi"] = np.nan; auc["boot_reps"] = np.nan
for m, (lo, hi, n) in ci.items():
    k = (auc.scope == "all_unique_frames") & (auc.level == "frame") & (auc.measure == m)
    auc.loc[k, ["boot_ci_lo", "boot_ci_hi", "boot_reps"]] = [lo, hi, n]
auc.to_csv(f"{OUT}/auroc.csv", index=False)

# separation margin
sep = []
for m in MEAS:
    sep.append(dict(measure=m, pos_min=d.loc[d.label == 1, m].min(), pos_max=d.loc[d.label == 1, m].max(),
                    neg_min=d.loc[d.label == 0, m].min(), neg_max=d.loc[d.label == 0, m].max()))
pd.DataFrame(sep).to_csv(f"{OUT}/class_ranges.csv", index=False)

# ---------------------------------------------------------------- mean mask images per class
def mask224(rel):
    with Image.open(os.path.join(ROOT, rel)) as im:
        a = np.asarray(T.Resize((224, 224))(im.convert("RGB")))
    return (a.max(2) <= 10)

samp = pd.concat([d[d.label == l].sample(300, random_state=0) for l in (0, 1)])
with Pool(ARGS.workers) as p:
    masks = p.map(mask224, samp.frame_path.tolist())
masks = np.array(masks)
lab = samp.label.to_numpy()
mm = [masks[lab == l].mean(0) for l in (0, 1)]
canvas = np.concatenate([mm[0], np.full((224, 8), 0.5), mm[1], np.full((224, 8), 0.5), np.clip(mm[1] - mm[0], 0, 1)], axis=1)
Image.fromarray((255 * (1 - canvas)).astype(np.uint8)).resize((canvas.shape[1] * 2, 448), Image.NEAREST).save(f"{OUT}/mean_black_mask_neg_pos_diff.png")

# ---------------------------------------------------------------- rotation corners
torch.manual_seed(0)
rot = T.RandomRotation(180)  # transforms.py:383, default fill=0, interpolation NEAREST
white = Image.new("RGB", (224, 224), (255, 255, 255))
fr = []
for i in range(5000):
    a = np.asarray(rot(white)).max(2)
    fr.append((a == 0).mean())
fr = np.array(fr)
rot_rows = [dict(quantity="corner_black_fraction_224_white_input", mean=fr.mean(), sd=fr.std(), median=np.median(fr),
                 p5=np.percentile(fr, 5), p95=np.percentile(fr, 95), max=fr.max(), n_angles=len(fr))]

# per-class combined: actual train transforms on ~200 frames per class, fixed seeds
from_pipeline = []
geo = T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(180)])
full = T.Compose([T.Resize((224, 224)), T.ColorJitter(brightness=0.4, contrast=0.5, saturation=0.25, hue=0.01),
                  T.GaussianBlur((25, 25), sigma=(0.001, 2.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(180)])
none_ = T.Resize((224, 224))
samp2 = pd.concat([d[d.label == l].sample(200, random_state=1) for l in (0, 1)])

def black_stats(a):
    mx = a.max(2)
    from scipy import ndimage
    m10 = mx <= 10
    lab_, _ = ndimage.label(m10)
    e = np.unique(np.concatenate([lab_[0], lab_[-1], lab_[:, 0], lab_[:, -1]])); e = e[e > 0]
    return m10.mean(), (mx <= 20).mean(), np.isin(lab_, e).mean()

def aug_one(args):
    i, rel = args
    with Image.open(os.path.join(ROOT, rel)) as im:
        im = im.convert("RGB")
        out = {"frame_path": rel}
        for name, tf in (("none", none_), ("geo", geo), ("full", full)):
            for rep in range(5):
                torch.manual_seed(1000 * i + rep)
                b10, b20, bb = black_stats(np.asarray(tf(im)))
                out[f"{name}_r{rep}_black10"] = b10; out[f"{name}_r{rep}_black20"] = b20; out[f"{name}_r{rep}_border"] = bb
    return out

with Pool(ARGS.workers) as p:
    res = p.map(aug_one, list(enumerate(samp2.frame_path.tolist())))
ra = pd.DataFrame(res).merge(samp2[["frame_path", "label"]], on="frame_path")
ra.to_csv(f"{OUT}/rotation_sample_frames.csv", index=False)
for name in ("none", "geo", "full"):
    for q in ("black10", "black20", "border"):
        cols = [f"{name}_r{r}_{q}" for r in range(5)]
        for l in (0, 1):
            v = ra.loc[ra.label == l, cols].to_numpy().ravel()
            rot_rows.append(dict(quantity=f"train_transform_{name}_{q}_frac", label=l, mean=v.mean(), sd=v.std(),
                                 median=np.median(v), p5=np.percentile(v, 5), p95=np.percentile(v, 95), max=v.max(), n_angles=len(v)))
        v0 = ra.loc[ra.label == 0, cols].to_numpy().ravel(); v1 = ra.loc[ra.label == 1, cols].to_numpy().ravel()
        y = np.r_[np.zeros(len(v0)), np.ones(len(v1))]
        rot_rows.append(dict(quantity=f"train_transform_{name}_{q}_frac_AUROC_higher_is_pos", mean=roc_auc_score(y, np.r_[v0, v1])))
pd.DataFrame(rot_rows).to_csv(f"{OUT}/rotation_corners.csv", index=False)

# ---------------------------------------------------------------- occlusion
pert = pd.concat([pd.read_csv(f, low_memory=False).assign(pack=os.path.basename(os.path.dirname(f)))
                  for f in sorted(glob.glob(f"{PACKS}/sun_cv5_r?_f?_perturb/test.csv"))], ignore_index=True)
pert = pert[pert.perturbation_id.astype(str).str.startswith("occ")].copy()

def occ_one(args):
    rel, specs = args
    m = mask224(rel)
    out = []
    for pid, spec, pk in specs:
        coords, _, size = spec.partition("@")
        x0, y0, x1, y1 = (int(v) for v in coords.split(","))
        box = np.zeros((224, 224), bool)
        box[max(0, y0):min(223, y1) + 1, max(0, x0):min(223, x1) + 1] = True  # ImageDraw inclusive corners
        out.append((rel, pk, pid, box.mean(), (box & m).mean(), (box | m).mean(), m.mean()))
    return out

jobs = [(rel, list(zip(g.perturbation_id, g.occlusion_box, g.pack))) for rel, g in pert.groupby("frame_path")]
with Pool(ARGS.workers) as p:
    res = p.map(occ_one, jobs, chunksize=20)
occ = pd.DataFrame([r for rr in res for r in rr], columns=["frame_path", "pack", "perturbation_id", "box_frac", "box_overlap_existing_black", "black10_after", "black10_before"])
occ = occ.merge(d[["frame_path", "label"]], on="frame_path")
occ.to_csv(f"{OUT}/occlusion_rows.csv", index=False)
os_ = occ.groupby(["perturbation_id", "label"]).agg(n=("box_frac", "size"), box_frac_mean=("box_frac", "mean"), box_frac_min=("box_frac", "min"),
                                                   box_frac_max=("box_frac", "max"), overlap_mean=("box_overlap_existing_black", "mean"),
                                                   black10_before_mean=("black10_before", "mean"), black10_after_mean=("black10_after", "mean"),
                                                   black10_after_median=("black10_after", "median")).reset_index()
pos_ref = d.loc[d.label == 1, "r224_black10_frac"]
os_["frac_after_above_pos_min"] = occ.groupby(["perturbation_id", "label"]).black10_after.apply(lambda s: (s > pos_ref.min()).mean()).values
os_["frac_after_above_pos_median"] = occ.groupby(["perturbation_id", "label"]).black10_after.apply(lambda s: (s > pos_ref.median()).mean()).values
os_.to_csv(f"{OUT}/occlusion_vs_class_black.csv", index=False)
# ---------------------------------------------------------------- black viewport fraction by class (article)
fr = d[["frame_path", "label", "r224_border_black_frac"]]
cls = []


def class_row(name, x):
    v = x.r224_border_black_frac
    neg, pos = v[x.label == 0], v[x.label == 1]
    cls.append(dict(frames=name, n_neg=len(neg), n_pos=len(pos), neg_mean=neg.mean(), neg_sd=neg.std(), neg_min=neg.min(),
                    neg_max=neg.max(), pos_mean=pos.mean(), pos_sd=pos.std(), pos_min=pos.min(), pos_max=pos.max(),
                    auroc_higher_is_pos=roc_auc_score(x.label, v)))


class_row("all unique frames used", fr)
cvm = mem[mem.pack.str.startswith("sun_cv5")]
for sp in ("train", "val", "test"):
    class_row(f"cross-validation {sp}, pooled over 15 cells", cvm[cvm.split == sp][["frame_path"]].merge(fr, on="frame_path"))
for sp in ("train", "val", "test"):
    class_row(f"sun_full {sp}", mem[(mem.pack == "sun_full") & (mem.split == sp)][["frame_path"]].merge(fr, on="frame_path"))
pd.DataFrame(cls).to_csv(f"{OUT}/viewport_black_by_class.csv", index=False)
print("done")
