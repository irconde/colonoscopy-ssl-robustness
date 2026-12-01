#!/usr/bin/env python3
"""Frozen-encoder probe (exploratory, not in the analysis plan).

For every pretrained encoder (no fine-tuning) and every cross-validation pack, extract the CLS token
and the mean-pooled patch tokens of the final normalised ViT-B layer, without augmentation, for the
train/val/test frames and for every condition of the fold's perturbation pack (same rendering as the
robustness evaluation). Features are cached per encoder under --cache (float16). A one-hidden-layer
MLP (256 units, ReLU) is trained on the standardised train features with Adam (lr 1e-3, weight decay
1e-4, batch 256) and early stopping on validation loss (patience 10, at most 200 epochs); test AUROC
is reported for the clean and every perturbed condition. Output: --out/probe_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from colonoscopy_ssl_robustness import utils  # noqa: E402
from colonoscopy_ssl_robustness.classification.data.transforms import ClassificationTransforms  # noqa: E402

DEFAULT_MODELS = ["sup_in1k", "sup_imnet", "ssl_imnet", "ssl_imnet_99k_s0", "ssl_imnet_99k_s1",
                  "ssl_colon_s0", "ssl_colon_s1", "ssl_colon_ssl4gie"]


def build_encoder(model_key: str) -> nn.Module:
    cfg = yaml.safe_load((ROOT / "config" / "model" / f"{model_key}.yaml").read_text())["model"]
    pre = cfg["pretraining"]
    ckpt = cfg.get("checkpoint")
    if pre in ("Hyperkvasir", "ImageNet_self"):
        return utils.get_MAE_backbone(str(ROOT / ckpt), True, 2, False, None)
    if pre == "ImageNet_class":
        return utils.get_ImageNet_or_random_ViT(True, 2, False, None, ImageNet_weights=(str(ROOT / ckpt), cfg.get("checkpoint_sha256")))
    if pre == "ImageNet1k_class":
        return utils.get_ImageNet_or_random_ViT(True, 2, False, None, ImageNet_weights=(str(ROOT / ckpt), cfg["checkpoint_sha256"]))
    raise ValueError(pre)


@torch.no_grad()
def tokens(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = model.patch_embed(x)
    cls = model.cls_token.expand(x.shape[0], -1, -1)
    x = torch.cat((cls, x), dim=1) + model.pos_embed
    for blk in model.blocks:
        x = blk(x)
    x = model.norm(x)
    return x[:, 0], x[:, 1:].mean(dim=1)


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], sun_root: Path):
        self.rows, self.root = rows, sun_root
        self.clean = ClassificationTransforms(stage="test", enable_perturbations=False)
        self.pert = ClassificationTransforms(stage="test", enable_perturbations=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(self.root / row["frame_path"])
        if row.get("perturbation_id"):
            return self.pert(img, row)
        return self.clean(img, None)


def extract(model, rows, sun_root, device, workers=8, batch=256):
    loader = torch.utils.data.DataLoader(Rows(rows, sun_root), batch_size=batch, num_workers=workers, pin_memory=True)
    cls_out, mean_out = [], []
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        for x in loader:
            c, m = tokens(model, x.to(device, non_blocking=True))
            cls_out.append(c.float().cpu().numpy().astype(np.float16))
            mean_out.append(m.float().cpu().numpy().astype(np.float16))
    return np.concatenate(cls_out), np.concatenate(mean_out)


def train_probe(xtr, ytr, xva, yva, seed, device):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    t = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=device)  # noqa: E731
    xtr_t, xva_t = t(xtr), t(xva)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=device)
    yva_t = torch.tensor(yva, dtype=torch.float32, device=device)
    net = nn.Sequential(nn.Linear(xtr.shape[1], 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, wait = float("inf"), None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(200):
        net.train()
        for idx in torch.randperm(len(xtr_t), generator=g).split(256):
            idx = idx.to(device)
            opt.zero_grad()
            loss_fn(net(xtr_t[idx]).squeeze(1), ytr_t[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(loss_fn(net(xva_t).squeeze(1), yva_t))
        if val < best - 1e-4:
            best, best_state, wait = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 10:
                break
    net.load_state_dict(best_state)
    net.eval()

    def score(x):
        with torch.no_grad():
            return torch.sigmoid(net(t(x)).squeeze(1)).cpu().numpy()

    return score, best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--packs", type=Path, default=ROOT / "data_packs")
    parser.add_argument("--roots", type=Path, default=ROOT / "data" / "roots.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "checkpoints" / "probe_features")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "cv_analysis" / "probe")
    parser.add_argument("--reps", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--limit", type=int, default=None, help="Rows per split (smoke test only)")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sun_root = Path(json.loads(args.roots.read_text())["sun"])
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "probe_results.csv"
    done = set()
    if out_path.exists():
        done = {(r["model"], int(r["rep"]), int(r["fold"])) for r in csv.DictReader(out_path.open())}
    seeds = {0: 47, 1: 29, 2: 13}
    for model_key in args.models:
        model = None
        for r in args.reps:
            for k in args.folds:
                if (model_key, r, k) in done:
                    continue
                if model is None:
                    model = build_encoder(model_key).to(device).eval()
                pack = args.packs / f"sun_cv5_r{r}_f{k}"
                feats = {}
                for split in ("train", "val", "test"):
                    rows = pd.read_csv(pack / f"{split}.csv").to_dict("records")[: args.limit]
                    feats[split] = (rows, *cached(model, model_key, rows, sun_root, device, args.cache))
                prow = pd.read_csv(Path(f"{pack}_perturb") / "test.csv", low_memory=False)
                prow = prow.where(pd.notna(prow), "").to_dict("records")[: args.limit]
                pcls, pmean = cached(model, model_key, prow, sun_root, device, args.cache)
                ytr = np.array([x["label"] for x in feats["train"][0]])
                yva = np.array([x["label"] for x in feats["val"][0]])
                yp = np.array([x["label"] for x in prow])
                conds = np.array([x["perturbation_id"] for x in prow])
                results = []
                for feat_name, col in (("cls", 1), ("mean_patch", 2)):
                    score, val_loss = train_probe(feats["train"][col].astype(np.float32), ytr,
                                                  feats["val"][col].astype(np.float32), yva, seeds[r], device)
                    pfeat = (pcls if col == 1 else pmean).astype(np.float32)
                    s = score(pfeat)
                    for c in sorted(set(conds)):
                        sel = conds == c
                        auc = roc_auc_score(yp[sel], s[sel]) if len(set(yp[sel])) == 2 else float("nan")
                        results.append({"model": model_key, "rep": r, "fold": k, "feature": feat_name,
                                        "condition": c, "auroc": auc, "val_loss": val_loss})
                write_header = not out_path.exists()
                with out_path.open("a", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(results[0]))
                    if write_header:
                        writer.writeheader()
                    writer.writerows(results)
                print(f"{model_key} r{r} f{k} done", flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


def cached(model, model_key, rows, sun_root, device, cache_dir: Path):
    """Features for ``rows``, cached by a hash of their identity (frame, perturbation, geometry)."""

    key = hashlib.sha256(
        json.dumps([[r["frame_path"], r.get("perturbation_id", ""), r.get("rng_seed", ""), r.get("occlusion_box", "")] for r in rows]).encode()
    ).hexdigest()[:20]
    path = cache_dir / model_key / f"{key}.npz"
    if path.exists():
        data = np.load(str(path))
        return data["cls"], data["mean"]
    cls, mean = extract(model, rows, sun_root, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), cls=cls, mean=mean)
    return cls, mean


if __name__ == "__main__":
    raise SystemExit(main())
