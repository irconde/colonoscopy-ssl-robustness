#!/usr/bin/env python3
"""Viewport-mask analysis, step 1 (deviation 19, post hoc): per-frame black measures of every SUN frame used.

For every unique frame of the cross-validation packs (data_packs/sun_cv5_r?_f?) and of the submitted split
(data_packs/sun_full), measured on the stored frame and after the 224 x 224 evaluation resize: letterbox
padding (full dark rows/columns at the edges, max channel <= 5), dark fractions (max channel <= 10 and <= 20)
and the border-connected black fraction (max channel <= 10, 4-connected to the image border), which is the
black viewport fraction reported in the article. Read-only on the data.

  python scripts/viewport_black_measure.py --out <dir> [--roots data/roots.json] [--workers 40]

Writes pack_membership_long.csv (one row per pack row) and frames.csv (one row per unique frame) to --out.
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from torchvision import transforms as T

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKS = os.path.join(REPO, "data_packs")
ROOT = None  # SUN root (roots.json key "sun"), set in main
RESIZE = T.Resize((224, 224))  # evaluation transform of classification/data/transforms.py (no augmentation at val/test)


def pad_widths(mx, thr=5):
    """Contiguous full rows/cols from each edge whose pixels are all <= thr (max over channels)."""
    dark = mx <= thr
    rows = dark.all(axis=1)
    cols = dark.all(axis=0)

    def run(v):
        n = 0
        for x in v:
            if not x:
                break
            n += 1
        return n

    t, b = run(rows), run(rows[::-1])
    l, r = run(cols), run(cols[::-1])
    h, w = mx.shape
    if t >= h:  # entirely dark
        return h, 0, w, 0
    return t, b, l, r


def measures(arr):
    mx = arr.max(axis=2)
    h, w = mx.shape
    t, b, l, r = pad_widths(mx)
    pad = np.zeros_like(mx, dtype=bool)
    pad[:t, :] = True
    pad[h - b:, :] = True if b else pad[h - b:, :]
    pad[:, :l] = True
    pad[:, w - r:] = True if r else pad[:, w - r:]
    m10 = mx <= 10
    lab, n = ndimage.label(m10)  # 4-connectivity
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge > 0]
    border = np.isin(lab, edge)
    N = float(h * w)
    return {
        "w": w, "h": h,
        "pad_top": t, "pad_bottom": b, "pad_left": l, "pad_right": r,
        "pad_frac": pad.sum() / N,
        "black10_frac": m10.sum() / N,
        "black20_frac": (mx <= 20).sum() / N,
        "border_black_frac": border.sum() / N,
    }


def one(rel):
    with Image.open(os.path.join(ROOT, rel)) as im:
        im = im.convert("RGB")
        a = np.asarray(im)
        s = np.asarray(RESIZE(im))
    out = {"frame_path": rel}
    for k, v in measures(a).items():
        out["disk_" + k] = v
    for k, v in measures(s).items():
        out["r224_" + k] = v
    return out


def load_membership():
    rows = []
    files = sorted(glob.glob(f"{PACKS}/sun_cv5_r?_f?/*.csv")) + sorted(glob.glob(f"{PACKS}/sun_full/*.csv"))
    for f in files:
        pack = os.path.basename(os.path.dirname(f))
        d = pd.read_csv(f, low_memory=False)
        d["pack"] = pack
        cols = ["frame_path", "label", "case_id", "source_case_id", "split", "pack"]
        if "recording_id" in d.columns:
            cols.append("recording_id")
        rows.append(d[cols])
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", default=os.path.join(REPO, "data", "roots.json"))
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    OUT = args.out
    with open(args.roots) as fh:
        ROOT = json.load(fh)["sun"]
    os.makedirs(OUT, exist_ok=True)
    mem = load_membership()
    mem.to_csv(f"{OUT}/pack_membership_long.csv", index=False)
    frames = sorted(mem.frame_path.unique())
    print(len(frames), "unique frames", file=sys.stderr)
    with Pool(args.workers) as p:
        res = p.map(one, frames, chunksize=50)
    df = pd.DataFrame(res)
    # static attributes
    rec = mem.dropna(subset=["recording_id"]).drop_duplicates("frame_path").set_index("frame_path")["recording_id"]
    # recordings for frames only in sun_full: map by source case (positive case id / negative source video)
    src_rec = mem.dropna(subset=["recording_id"]).drop_duplicates("source_case_id").set_index("source_case_id")["recording_id"]
    attrs = mem.drop_duplicates("frame_path").set_index("frame_path")[["label", "source_case_id"]]
    df = df.join(attrs, on="frame_path")
    df["recording_id"] = df.frame_path.map(rec)
    miss = df.recording_id.isna()
    df.loc[miss, "recording_id"] = df.loc[miss, "source_case_id"].map(src_rec)
    # case ids per pack differ for negatives (virtual chunks); keep source case + per-pack membership
    wide = mem.pivot_table(index="frame_path", columns="pack", values="split", aggfunc="first")
    case_wide = mem.pivot_table(index="frame_path", columns="pack", values="case_id", aggfunc="first")
    case_wide.columns = [f"case_{c}" for c in case_wide.columns]
    df = df.join(wide, on="frame_path").join(case_wide, on="frame_path")
    df.to_csv(f"{OUT}/frames.csv", index=False)
    print(df.shape, df.recording_id.isna().sum(), "missing recordings", file=sys.stderr)
