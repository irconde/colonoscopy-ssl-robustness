#!/usr/bin/env python
"""Build the set of pairs inspected by eye for the pretraining/evaluation near-duplicate check.

Reads candidates_verified.csv and pairs_<eval>__<pre>_emb.npz written by dataset_overlap.py and
writes inspection_set.csv with one row per pair and a category:
  A  every pretraining image whose best candidate pair has SSIM >= 0.85 (one pair per pretraining image)
  B  the 32 evaluation images per evaluation set closest to HyperKvasir in embedding space
  C  the 16 most similar pairs (SSIM) per evaluation set among textured views (grey SD >= 20 in both)
  D  the 16 most similar pairs (SSIM) per evaluation set among pairs within the pipeline's pHash
     threshold (whole-frame pHash distance <= 4)
HyperKvasir raw and cleaned copies of the same file count as one pretraining image.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
d = pd.read_csv(out / "candidates_verified.csv")
d["pre_file"] = d.pre_path.map(os.path.basename)
d["eval_case"] = d.eval_path.map(lambda p: os.path.basename(p).split(".")[0])
d = d.sort_values("ssim", ascending=False).drop_duplicates(["eval_path", "pre_file"])
d["pre_n_eval_cases"] = d.pre_file.map(d.groupby("pre_file").eval_case.nunique())
parts = []
a = d[d.ssim >= 0.85].drop_duplicates("pre_file").assign(category="A")
parts.append(a)
for ev in ("sun", "polypgen"):
    e = d[d["eval"] == ev]
    parts.append(e[(e.eval_sd >= 20) & (e.pre_sd >= 20)].head(16).assign(category="C"))
    parts.append(e[e.metrics.str.contains("phash_full")].head(16).assign(category="D"))
    paths = {k: np.load(out / f"hash_{k}.npz")["paths"] for k in (ev, "hk_raw", "hk_r")}
    rows = []
    for pre in ("hk_raw", "hk_r"):
        z = np.load(out / f"pairs_{ev}__{pre}_emb.npz")
        for q in np.argsort(-z["nn_s"])[:64]:
            rows.append({"eval": ev, "pre": pre, "cos": float(z["nn_s"][q]), "eval_path": paths[ev][q],
                         "pre_path": paths[pre][z["nn_i"][q]]})
    b = pd.DataFrame(rows).sort_values("cos", ascending=False)
    b["pre_file"] = b.pre_path.map(os.path.basename)
    b = b.drop_duplicates(["eval_path", "pre_file"]).head(32).assign(category="B")
    parts.append(b)
s = pd.concat(parts, ignore_index=True)
s["label"] = s.apply(lambda r: f"{r.category} " + (f"cos={r.cos:.3f}" if r.category == "B" else f"ssim={r.ssim:.3f}"),
                     axis=1)
s["verdict"] = ""
s.to_csv(out / "inspection_set.csv", index=False)
print(s.groupby(["category", "eval"]).size())
