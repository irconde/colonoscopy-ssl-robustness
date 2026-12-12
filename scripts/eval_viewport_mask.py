#!/usr/bin/env python3
"""Viewport-mask analysis, step 4 (deviation 19, post hoc): common mask at test time only.

Evaluation only. The geo checkpoints of the primary grid (best validation loss, frozen validation threshold)
score the clean and black-occlusion test frames of the Phase 2 pack of each cell without and with the
common viewport mask M (pixels of M set to 0 after the resize and the perturbation), and the 20% occlusion
with the mean fill under M. The unmasked scores are checked against the stored per-frame outputs.

  python scripts/eval_viewport_mask.py --mask <M_224.npy> --out <dir> CELL [CELL ...]   (CELL = r<r>f<k>, e.g. r0f0)

Writes <out>/cells/metrics_r<r>f<k>.csv and frame_probs_r<r>f<k>.csv.gz; scripts/summarize_viewport_mask.py
summarises them. Needs a GPU.
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from colonoscopy_ssl_robustness import utils
from colonoscopy_ssl_robustness.classification.data.packs import _load_datasets
from colonoscopy_ssl_robustness.classification.data.transforms import ClassificationTransforms, PerRowPerturbations

REPO = Path(__file__).resolve().parents[1]
OUT = None   # --out
M = None     # --mask
CV = None    # --cv
ROOTS = None  # --roots
MODELS = ["sup_in1k", "sup_imnet", "ssl_imnet", "ssl_imnet_99k_s0", "ssl_imnet_99k_s1", "ssl_colon_s0", "ssl_colon_s1",
          "ssl_colon_ssl4gie", "ssl_colon_np", "ssl_imnet_99k_np", "ssl_colon_rcp_s0", "ssl_colon_rcp_s1",
          "ssl_imnet_99k_rcp_s0", "ssl_imnet_99k_rcp_s1"]
SEEDS = {0: 47, 1: 29, 2: 13}
BASE_CONDS = ["clean", "occ_a0p05", "occ_a0p10", "occ_a0p20"]

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class Items(Dataset):
    """(path, row, apply_mask) -> uint8 224x224x3 exactly as ClassificationTransforms builds it before ToTensor."""

    def __init__(self, items):
        self.items = items
        self.tf = ClassificationTransforms(stage="test", image_size=224, enable_perturbations=True)
        self.pert = PerRowPerturbations(b"colonoscopy_ssl_robustness")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, row, mask = self.items[i]
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = self.tf._pre_tensor(img)          # transforms.py:370 Resize((224,224))
            img = self.pert(img, row)               # transforms.py:391 per-row perturbation (box drawn after resize)
        a = np.array(img, dtype=np.uint8)
        if mask:
            a[M] = 0                                # common corner mask applied last
        return torch.from_numpy(a)


def to_input(u8):
    x = u8.permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def build_model(cfg):
    a = cfg["args"]
    pre = a["pretraining"]
    if pre in ("Hyperkvasir", "ImageNet_self"):
        model = utils.get_MAE_backbone(a["ckpt"], True, 2, True, None)
    elif pre in ("ImageNet1k_class", "ImageNet_class"):
        sha = a.get("ckpt_sha256")
        if not sha:
            from colonoscopy_ssl_robustness.models.models import SUP_IMNET_SHA256
            sha = SUP_IMNET_SHA256
        model = utils.get_ImageNet_or_random_ViT(True, 2, True, None, ImageNet_weights=(a["ckpt"], sha))
    else:
        raise ValueError(pre)
    st = torch.load(a["parent_checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(st["model_state_dict"] if "model_state_dict" in st else st)
    return model


def metrics(y, p, tau):
    y = np.asarray(y); p = np.asarray(p)
    pred = p >= tau
    neg, pos = y == 0, y == 1
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                fpr_neg=pred[neg].mean(), recall_pos=pred[pos].mean(), n=len(y), n_pos=int(pos.sum()), n_neg=int(neg.sum()))


def run_cell(r, k):
    t0 = time.time()
    pack = f"sun_cv5_r{r}_f{k}_perturb"
    roots = json.load(open(ROOTS))
    ds = _load_datasets({"test": pack}, pack_root=REPO / "data_packs", roots_map=roots, image_size=224,
                        hmac_key=b"colonoscopy_ssl_robustness", perturbation_splits=["test"],
                        transform_overrides=None, snapshot_dir=None)["test"]
    paths, meta, labels = ds._paths, ds._meta, ds.labels_list
    pids = [str(m.get("perturbation_id") or m.get("variant") or "clean") for m in meta]
    sel = [i for i, p in enumerate(pids) if p in BASE_CONDS]
    items, keys = [], []
    for i in sel:
        items.append((paths[i], meta[i], False)); keys.append((i, pids[i], False))
        items.append((paths[i], meta[i], True)); keys.append((i, pids[i] + "+M", True))
        if pids[i] == "occ_a0p20":
            row = dict(meta[i]); row["variant"] = "occfill_mean_a0p20"; row["perturbation_id"] = "occfill_mean_a0p20"
            items.append((paths[i], row, True)); keys.append((i, "occfill_mean_a0p20+M", True))
    loader = DataLoader(Items(items), batch_size=256, num_workers=24, shuffle=False)
    imgs = torch.cat(list(loader), 0)  # uint8 N x 224 x 224 x 3
    t1 = time.time()
    key_df = pd.DataFrame(keys, columns=["pack_row", "condition", "masked"])
    key_df["label"] = [labels[i] for i in key_df.pack_row]
    key_df["frame_path"] = [paths[i] for i in key_df.pack_row]
    key_df["case_id"] = [meta[i].get("case_id") for i in key_df.pack_row]
    rows, probs_all = [], {}
    for model_key in MODELS:
        base = CV / f"geo/r{r}/f{k}/{model_key}"
        rdir = glob.glob(str(base / "robustness" / pack))
        if not (base / "DONE").exists() or not rdir:
            continue
        rdir = Path(rdir[0])
        cfg = yaml.safe_load(open(rdir / "config.yaml"))
        mjs = json.load(open(glob.glob(str(rdir / "*.metrics.json"))[0]))
        tau = float(mjs["test_primary"]["tau"])
        model = build_model(cfg).cuda().eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(imgs), 256):
                lg = model(to_input(imgs[s:s + 256].cuda(non_blocking=True))).float()
                out.append(torch.sigmoid(lg[:, 1] - lg[:, 0]).cpu())
        prob = torch.cat(out).numpy()
        del model; torch.cuda.empty_cache()
        # sanity vs stored per-row outputs (pack order)
        stored = pd.read_csv(glob.glob(str(rdir / "*_test_outputs.csv"))[0])
        assert len(stored) == len(paths)
        unm = (~key_df.masked.to_numpy()) & key_df.condition.isin(BASE_CONDS).to_numpy()
        sp = stored.prob.to_numpy()[key_df.pack_row.to_numpy()[unm]]
        assert (stored.label.to_numpy()[key_df.pack_row.to_numpy()[unm]] == key_df.label.to_numpy()[unm]).all()
        maxdiff = float(np.abs(sp - prob[unm]).max())
        for cond, g in key_df.assign(prob=prob).groupby("condition"):
            m = metrics(g.label, g.prob, tau)
            if cond in BASE_CONDS:
                ss = stored.iloc[g.pack_row.to_numpy()]
                ms = metrics(ss.label, ss.prob, tau)
                m.update(stored_auroc=ms["auroc"], stored_fpr_neg=ms["fpr_neg"], stored_recall_pos=ms["recall_pos"])
            rows.append(dict(regime="geo", rep=r, fold=k, model=model_key, tau=tau, condition=cond, max_abs_prob_diff_vs_stored=maxdiff, **m))
        probs_all[model_key] = prob
    res = pd.DataFrame(rows)
    res["cell_runtime_s"] = time.time() - t0
    res["preprocess_s"] = t1 - t0
    res.to_csv(OUT / f"cells/metrics_r{r}f{k}.csv", index=False)
    fo = key_df.drop(columns=["masked"]).copy()
    for mk, p in probs_all.items():
        fo[mk] = p
    fo.to_csv(OUT / f"cells/frame_probs_r{r}f{k}.csv.gz", index=False)
    print(f"r{r}f{k} done in {time.time()-t0:.1f}s (preprocess {t1-t0:.1f}s, {len(items)} images)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cv", type=Path, default=REPO / "checkpoints/classification/cv")
    ap.add_argument("--roots", type=Path, default=REPO / "data/roots.json")
    ap.add_argument("cells", nargs="+")
    args = ap.parse_args()
    OUT, CV, ROOTS = args.out, args.cv, args.roots
    M = np.load(str(args.mask))
    (OUT / "cells").mkdir(parents=True, exist_ok=True)
    for c in args.cells:
        run_cell(int(c[1]), int(c[3]))
