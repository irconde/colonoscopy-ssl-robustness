#!/usr/bin/env python3
"""Viewport-mask analysis, step 3 (deviation 19, post hoc): the common viewport mask M.

M is the union, over every unique SUN frame of the packs (frames.csv of scripts/viewport_black_measure.py),
of the border-connected pixels with maximum channel value 10 or less after the 224 x 224 evaluation resize
(the 1%-of-frames rule below is a fallback that was not needed). The script also checks the standardisation:
after setting M to 0, the black fraction by class and its AUROC.

  python scripts/build_viewport_mask.py --frames <dir>/frames.csv --out <dir> [--roots data/roots.json]

Writes M_224.npy (boolean 224 x 224, passed to --viewport-mask / VIEWPORT_MASK / MASK), M_224.png,
border_black_count_224.npy, mask_standardised_frames.csv and mask_M_summary.csv, and prints the SHA-256 of
M_224.npy. The mask used in the article has SHA-256
c320b6d83964efec600002d97b46460d7f8edbb327fa108a9fda079ea0c3e54b (0.0589 of the image).
"""
import argparse
import hashlib
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from torchvision import transforms as T

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = None  # SUN root (roots.json key "sun"), set in main
RES = T.Resize((224, 224))


def border_black(a):
    m = a.max(2) <= 10
    lab, _ = ndimage.label(m)
    e = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    e = e[e > 0]
    return np.isin(lab, e)


def load(rel):
    with Image.open(os.path.join(ROOT, rel)) as im:
        return np.asarray(RES(im.convert("RGB")))


def one(rel):
    return border_black(load(rel))


def after_mask(args):
    rel, M = args
    a = load(rel).copy()
    a[M] = 0
    bb = border_black(a)
    return bb.mean(), (a.max(2) <= 10).mean(), (bb & ~M).sum()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="frames.csv of scripts/viewport_black_measure.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", default=os.path.join(REPO, "data", "roots.json"))
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    OUT = args.out
    with open(args.roots) as fh:
        ROOT = json.load(fh)["sun"]
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv(args.frames, usecols=["frame_path", "label", "source_case_id", "recording_id"])
    with Pool(args.workers) as p:
        masks = p.map(one, d.frame_path.tolist(), chunksize=50)
    cnt = np.sum(np.array(masks, dtype=np.uint16), axis=0)
    np.save(f"{OUT}/border_black_count_224.npy", cnt)
    n = len(masks)
    union = cnt > 0
    pos_union = np.sum(np.array([m for m, l in zip(masks, d.label) if l == 1]), axis=0) > 0
    pos_all = np.sum(np.array([m for m, l in zip(masks, d.label) if l == 1]), axis=0) == (d.label == 1).sum()
    m1 = cnt >= 0.01 * n
    rows = [dict(mask="union_all", frac=union.mean()), dict(mask="black_in>=1%_frames", frac=m1.mean()),
            dict(mask="union_positives", frac=pos_union.mean()), dict(mask="black_in_all_positives", frac=pos_all.mean())]
    for t in (0.05, 0.10, 0.5):
        rows.append(dict(mask=f"black_in>={int(t*100)}%_frames", frac=(cnt >= t * n).mean()))
    print(pd.DataFrame(rows))
    # choose M: union unless it exceeds the positive union by much
    M = union if union.mean() <= pos_union.mean() * 1.1 else m1
    choice = "union_all" if M is union else "black_in>=1%_frames"
    np.save(f"{OUT}/M_224.npy", M)
    Image.fromarray((~M * 255).astype(np.uint8)).resize((448, 448), Image.NEAREST).save(f"{OUT}/M_224.png")
    with Pool(args.workers) as p:
        res = p.map(after_mask, [(r, M) for r in d.frame_path], chunksize=50)
    d["bb_after"], d["black10_after"], d["bb_outside_M_px"] = zip(*res)
    d.to_csv(f"{OUT}/mask_standardised_frames.csv", index=False)
    out = []
    for m in ("bb_after", "black10_after"):
        g = d.groupby("label")[m]
        out.append(dict(mask_choice=choice, M_frac=M.mean(), measure=m, neg_mean=g.mean()[0], pos_mean=g.mean()[1],
                        neg_min=g.min()[0], neg_max=g.max()[0], pos_min=g.min()[1], pos_max=g.max()[1],
                        auroc_higher_is_pos=roc_auc_score(d.label, d[m])))
    out.append(dict(mask_choice=choice, measure="frames_with_border_black_outside_M", neg_mean=(d[d.label == 0].bb_outside_M_px > 0).mean(),
                    pos_mean=(d[d.label == 1].bb_outside_M_px > 0).mean()))
    r = pd.DataFrame(out)
    pd.concat([pd.DataFrame(rows).assign(kind="mask_area"), r.assign(kind="standardisation")]).to_csv(f"{OUT}/mask_M_summary.csv", index=False)
    print(r.to_string())
    with open(f"{OUT}/M_224.npy", "rb") as fh:
        print("M_224.npy SHA-256", hashlib.sha256(fh.read()).hexdigest(), "fraction", float(M.mean()))
