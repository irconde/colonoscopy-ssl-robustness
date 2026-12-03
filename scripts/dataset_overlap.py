#!/usr/bin/env python
"""Near-duplicate check between pretraining corpora and evaluation sets (Editor 2).

Stages (run in order; each writes to --out):

  hash     Perceptual hashes of every image of every set. Three 64-bit hashes per image:
           phash_full (imagehash.phash on the whole frame, the hash and size the SUN cleaning
           pipeline uses, threshold 4), and phash_c / dhash_c on a canonical view: the frame is
           cropped to the box of rows and columns with enough non-black pixels (removes letterbox
           and viewport borders, which differ between datasets and preprocessing pipelines, without
           being widened by thin text overlays) and then to the central 70% of that box (removes
           on-screen text, timestamps and corner masks). The hash stage also hashes 500 SUN and 500
           PolypGen frames after five synthetic re-encodings (calibration positives).
  embed    Global image embeddings of the canonical view with a supervised ImageNet-1k ViT-B/16
           (AugReg, never trained on endoscopy), L2-normalised CLS token. A second screen that is
           robust to crops, rescaling and colour changes that perceptual hashes miss.
  match    For every evaluation image, the nearest pretraining image under each hash (Hamming
           distance) and under the embedding (cosine similarity), plus every pair within the loose
           screening limits. Also the calibration distributions used to justify the thresholds:
             positives  the same HyperKvasir frame before and after the cleaning pipeline (raw vs
                        rebuilt set, matched by file name), and synthetic re-encodings of SUN and
                        PolypGen frames (JPEG q=50, 0.5x resize, Gaussian blur, brightness, 5% crop);
             negatives  for each SUN frame, its nearest SUN frame from a different case (different
                        patient or video): the closest unrelated colonoscopy frame.
  verify   SSIM of the grey canonical views for every candidate pair (an evaluation image whose
           nearest pretraining image is within the screening limits of --thr), plus SSIM of the
           positive and hard-negative calibration pairs. overlap_inspection_set.py then picks the
           pairs for visual inspection and overlap_sheet.py renders them.

Hamming distances and cosine similarities are computed on the GPU as matrix products.
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DATA = Path("/home/irconde/workspace/data")
SETS = {
    # pretraining corpora
    "hk_raw": ("pretrain", DATA / "hyperkvasir-unlabeled-extracted/unlabeled-images/images"),
    "hk_r": ("pretrain", DATA / "hyperkvasir-unlabeled-r"),
    "imagenet_train": ("pretrain", DATA / "imagenet_train"),
    # evaluation sets
    "sun": ("eval", Path("/home/irconde/workspace_cbmp/code/SSL4POLYP/data/sun/images")),
    "polypgen": ("eval", Path("/home/irconde/workspace_cbmp/code/SSL4POLYP/data/polypgen/images")),
}
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BLACK = 20        # grey level below which a pixel counts as border
CENTRE = 0.70     # fraction of the content box kept by the canonical view
PROJ = 0.25       # row/column share of content pixels, relative to the maximum, kept in the box


def list_images(root: Path) -> list[str]:
    out = []
    for dirpath, _, files in os.walk(root, followlinks=True):
        out += [os.path.join(dirpath, f) for f in files if os.path.splitext(f)[1].lower() in EXT]
    return sorted(out)


def canonical(img):
    """Crop to the non-black bounding box, then to its central CENTRE fraction."""
    from PIL import Image  # noqa: F401
    # The content box keeps the rows and columns whose share of non-black pixels is at least
    # PROJ of the largest share, so thin overlays in the border (timestamps, text) do not widen it.
    m = np.asarray(img.convert("L")) > BLACK
    cf, rf = m.mean(0), m.mean(1)
    if cf.max() < 0.05:  # (almost) black frame
        box = (0, 0, img.width, img.height)
    else:
        cols = np.where(cf >= PROJ * cf.max())[0]
        rows = np.where(rf >= PROJ * rf.max())[0]
        box = (cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)
    w, h = box[2] - box[0], box[3] - box[1]
    mx, my = w * (1 - CENTRE) / 2, h * (1 - CENTRE) / 2
    return img.crop((int(box[0] + mx), int(box[1] + my), int(box[2] - mx), int(box[3] - my)))


def h64(h) -> np.uint64:
    return np.uint64(int(str(h), 16))


def hash_one(path: str):
    import imagehash
    from PIL import Image
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            c = canonical(im)
            return (h64(imagehash.phash(im)), h64(imagehash.phash(c)), h64(imagehash.dhash(c)), 1)
    except Exception:
        return (np.uint64(0), np.uint64(0), np.uint64(0), 0)


def stage_hash(out: Path, names: list[str], workers: int):
    for name in names:
        f = out / f"hash_{name}.npz"
        if f.exists():
            print("skip", f); continue
        paths = list_images(SETS[name][1])
        print(name, len(paths), flush=True)
        with Pool(workers) as pool:
            res = pool.map(hash_one, paths, chunksize=256)
        a = np.array(res, dtype=np.uint64)
        np.savez(f, paths=np.array(paths), phash_full=a[:, 0], phash_c=a[:, 1], dhash_c=a[:, 2],
                 ok=a[:, 3].astype(bool))
        print(name, "done, unreadable:", int((a[:, 3] == 0).sum()), flush=True)
    for ev, seed in (("sun", 1), ("polypgen", 2)):
        f = out / f"synth_{ev}.npz"
        if ev in names and not f.exists():
            paths = list(np.load(out / f"hash_{ev}.npz")["paths"])
            syn = synthetic_positives(paths, 500, seed)
            np.savez(f, **{f"{t}/{k}": v for t, d in syn.items() for k, v in d.items()})


# ---------------------------------------------------------------- embeddings
def stage_embed(out: Path, names: list[str], ckpt: str, device: str, workers: int):
    import timm
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
    sd = torch.load(ckpt, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not [k for k in missing if not k.startswith("head")], missing
    model.eval().to(device).half()
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)  # AugReg normalisation
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)

    class DS(Dataset):
        def __init__(self, paths): self.paths = paths
        def __len__(self): return len(self.paths)
        def __getitem__(self, i):
            try:
                im = canonical(Image.open(self.paths[i]).convert("RGB")).resize((224, 224), Image.BICUBIC)
            except Exception:
                im = Image.new("RGB", (224, 224))
            x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
            return (x - mean) / std

    for name in names:
        f = out / f"emb_{name}.npy"
        if f.exists():
            print("skip", f); continue
        paths = list(np.load(out / f"hash_{name}.npz")["paths"])
        dl = DataLoader(DS(paths), batch_size=256, num_workers=workers)
        feats = []
        with torch.no_grad():
            for x in dl:
                z = model(x.to(device).half())
                feats.append(torch.nn.functional.normalize(z.float(), dim=1).half().cpu())
        np.save(f, torch.cat(feats).numpy())
        print(name, "embedded", len(paths), flush=True)


# ---------------------------------------------------------------- matching
def bits(h: np.ndarray):
    import torch
    b = np.unpackbits(h.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1)
    return torch.from_numpy(b.astype(np.float16) * 2 - 1)  # +-1, dot = 64 - 2*hamming


def hamming_nn(q: np.ndarray, d: np.ndarray, device: str, cap: int, same=None, block=1024):
    """Per query: min Hamming distance to d, its index, and all (qi, di, dist) with dist <= cap.
    same: optional (qgroup, dgroup) arrays; pairs with equal group are ignored."""
    import torch
    D = bits(d).to(device)
    nn_d = np.empty(len(q), np.int16); nn_i = np.empty(len(q), np.int64); pairs = []
    for s in range(0, len(q), block):
        Q = bits(q[s:s + block]).to(device)
        ham = ((64 - Q @ D.T) / 2).round()
        if same is not None:
            qg = torch.from_numpy(same[0][s:s + block]).to(device)
            dg = torch.from_numpy(same[1]).to(device)
            ham[qg[:, None] == dg[None, :]] = 99
        m, i = ham.min(1)
        nn_d[s:s + block] = m.cpu().numpy(); nn_i[s:s + block] = i.cpu().numpy()
        r, c = torch.nonzero(ham <= cap, as_tuple=True)
        if r.numel():
            pairs.append(np.stack([r.cpu().numpy() + s, c.cpu().numpy(), ham[r, c].cpu().numpy()], 1))
    pairs = np.concatenate(pairs).astype(np.int64) if pairs else np.zeros((0, 3), np.int64)
    return nn_d, nn_i, pairs


def cosine_nn(q: np.ndarray, d: np.ndarray, device: str, cap: float, same=None, block=1024):
    import torch
    D = torch.from_numpy(d).to(device)
    nn_s = np.empty(len(q), np.float32); nn_i = np.empty(len(q), np.int64); pairs = []
    for s in range(0, len(q), block):
        sim = torch.from_numpy(q[s:s + block]).to(device) @ D.T
        if same is not None:
            qg = torch.from_numpy(same[0][s:s + block]).to(device)
            dg = torch.from_numpy(same[1]).to(device)
            sim[qg[:, None] == dg[None, :]] = -1
        m, i = sim.max(1)
        nn_s[s:s + block] = m.float().cpu().numpy(); nn_i[s:s + block] = i.cpu().numpy()
        r, c = torch.nonzero(sim >= cap, as_tuple=True)
        if r.numel():
            pairs.append(np.stack([r.cpu().numpy() + s, c.cpu().numpy(),
                                   (sim[r, c].float().cpu().numpy() * 1e4).round()], 1))
    pairs = np.concatenate(pairs).astype(np.int64) if pairs else np.zeros((0, 3), np.int64)
    return nn_s, nn_i, pairs


def sun_case(paths):
    # SUN_0001.000254.jpg -> SUN_0001 ; NEG_SUN_case1.000001.jpg -> NEG_SUN_case1
    return np.array([os.path.basename(p).split(".")[0] for p in paths])


def synthetic_positives(paths, n, seed):
    """Re-encode n random frames five ways and hash them; returns hashes per transform."""
    import io
    import imagehash
    from PIL import Image, ImageEnhance, ImageFilter
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    tf = {
        "jpeg_q50": lambda im: Image.open(io.BytesIO(_jpeg(im, 50))).convert("RGB"),
        "resize_0.5": lambda im: im.resize((im.width // 2, im.height // 2), Image.BILINEAR),
        "blur_s1": lambda im: im.filter(ImageFilter.GaussianBlur(1)),
        "bright_1.15": lambda im: ImageEnhance.Brightness(im).enhance(1.15),
        "crop_5pct": lambda im: im.crop((int(im.width * .05), int(im.height * .05), im.width, im.height)),
    }
    out = {k: {"phash_full": [], "phash_c": [], "dhash_c": [], "idx": []} for k in tf}
    for i in pick:
        im = Image.open(paths[i]).convert("RGB")
        for k, f in tf.items():
            t = f(im); c = canonical(t)
            out[k]["phash_full"].append(h64(imagehash.phash(t)))
            out[k]["phash_c"].append(h64(imagehash.phash(c)))
            out[k]["dhash_c"].append(h64(imagehash.dhash(c)))
            out[k]["idx"].append(i)
    return {k: {kk: np.array(vv) for kk, vv in v.items()} for k, v in out.items()}


def _jpeg(im, q):
    import io
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); return b.getvalue()


def popcount(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def pct(a, qs=(0, 1, 5, 50, 95, 99, 100)):
    a = np.asarray(a, float)
    return {**{f"p{q}": float(np.percentile(a, q)) for q in qs}, "n": int(a.size)}


def stage_match(out: Path, device: str, cap_ham: int, cap_cos: float):
    H = {k: dict(np.load(out / f"hash_{k}.npz")) for k in SETS if (out / f"hash_{k}.npz").exists()}
    E = {k: np.load(out / f"emb_{k}.npy") for k in SETS if (out / f"emb_{k}.npy").exists()}
    hashes = ["phash_full", "phash_c", "dhash_c"]
    summary = {"sets": {k: int(len(v["paths"])) for k, v in H.items()},
               "unreadable": {k: int((~v["ok"]).sum()) for k, v in H.items()}}

    # ---- calibration: positives
    cal = {}
    raw, rr = H["hk_raw"], H["hk_r"]
    braw = {os.path.basename(p): i for i, p in enumerate(raw["paths"])}
    pi = np.array([(braw[os.path.basename(p)], j) for j, p in enumerate(rr["paths"])
                   if os.path.basename(p) in braw])
    for h in hashes:
        x = raw[h][pi[:, 0]] ^ rr[h][pi[:, 1]]
        cal[f"pos_hk_raw_vs_clean/{h}"] = pct(popcount(x))
    if "hk_raw" in E and "hk_r" in E:
        s = (E["hk_raw"][pi[:, 0]].astype(np.float32) * E["hk_r"][pi[:, 1]].astype(np.float32)).sum(1)
        cal["pos_hk_raw_vs_clean/emb_cos"] = pct(s)
    for ev in ("sun", "polypgen"):
        z = np.load(out / f"synth_{ev}.npz")
        for t in sorted({k.split("/")[0] for k in z.files}):
            for h in hashes:
                cal[f"pos_synth_{ev}_{t}/{h}"] = pct(popcount(H[ev][h][z[f"{t}/idx"]] ^ z[f"{t}/{h}"]))
    # ---- calibration: hard negatives (nearest SUN frame from another case)
    g = sun_case(H["sun"]["paths"])
    codes = np.unique(g, return_inverse=True)[1].astype(np.int32)
    neg = {}
    for h in hashes:
        d, _, _ = hamming_nn(H["sun"][h], H["sun"][h], device, -1, same=(codes, codes))
        neg[h] = d; cal[f"neg_sun_crosscase_nn/{h}"] = pct(d)
        cal[f"neg_sun_crosscase_nn/{h}"]["hist"] = np.bincount(d, minlength=65)[:33].tolist()
    if "sun" in E:
        s, _, _ = cosine_nn(E["sun"], E["sun"], device, 2.0, same=(codes, codes))
        cal["neg_sun_crosscase_nn/emb_cos"] = pct(s, (50, 95, 99, 99.9, 100))
        np.save(out / "neg_sun_crosscase_emb.npy", s)
    np.savez(out / "neg_sun_crosscase_ham.npz", **neg)
    summary["calibration"] = cal

    # ---- pretraining vs evaluation
    res = {}
    for ev in ("sun", "polypgen"):
        for pre in ("hk_raw", "hk_r", "imagenet_train"):
            if pre not in H:
                continue
            key = f"{ev}__{pre}"; r = {}
            for h in hashes:
                d, i, pairs = hamming_nn(H[ev][h], H[pre][h], device, cap_ham)
                r[h] = {"nn": pct(d), "hist_nn": np.bincount(d, minlength=65)[:33].tolist(),
                        "pairs_le_cap": int(len(pairs)),
                        "eval_images_le": {str(t): int((d <= t).sum()) for t in range(0, cap_ham + 1)}}
                np.savez(out / f"pairs_{key}_{h}.npz", nn_d=d, nn_i=i, pairs=pairs)
            if ev in E and pre in E:
                s, i, pairs = cosine_nn(E[ev], E[pre], device, cap_cos)
                r["emb_cos"] = {"nn": pct(s, (0, 50, 95, 99, 99.9, 100)), "pairs_ge_cap": int(len(pairs)),
                                "eval_images_ge": {f"{t:.2f}": int((s >= t).sum())
                                                   for t in (0.80, 0.85, 0.90, 0.95, 0.98)}}
                np.savez(out / f"pairs_{key}_emb.npz", nn_s=s, nn_i=i, pairs=pairs)
            res[key] = r
            print(key, json.dumps({h: r[h].get("eval_images_le", r[h].get("eval_images_ge")) for h in r}),
                  flush=True)
    summary["matches"] = res
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


VSIZE = 128  # side of the grey canonical view compared pixel by pixel


def gray_view(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        c = canonical(im.convert("RGB")).convert("L").resize((VSIZE, VSIZE), Image.BILINEAR)
    return np.asarray(c, dtype=np.float64)


def verify_one(pair):
    """SSIM between the grey canonical views, and the grey-level SD of each view (texture)."""
    from skimage.metrics import structural_similarity
    a, b = gray_view(pair[0]), gray_view(pair[1])
    return structural_similarity(a, b, data_range=255.0), a.std(), b.std()


def stage_verify(out: Path, workers: int, thr: dict, seed: int = 0):
    """Pixel-level verification of every candidate pair and the SSIM calibration sets.

    Candidates: for each evaluation image, its nearest pretraining image under each metric, kept
    when the distance is within the screening limit of that metric (`thr`)."""
    import csv
    P = {k: np.load(out / f"hash_{k}.npz")["paths"] for k in SETS if (out / f"hash_{k}.npz").exists()}
    cand = {}
    for f in sorted(out.glob("pairs_*__*_*.npz")):
        ev, rest = f.stem[len("pairs_"):].split("__")
        for m in ("phash_full", "phash_c", "dhash_c", "emb"):
            if rest.endswith("_" + m):
                pre, metric = rest[: -len(m) - 1], m
        z = np.load(f)
        hit = z["nn_s"] >= thr["emb"] if metric == "emb" else z["nn_d"] <= thr[metric]
        for q in np.where(hit)[0]:
            key = (ev, pre, int(q), int(z["nn_i"][q]))
            cand.setdefault(key, []).append(metric)
    keys = sorted(cand)
    print("candidate pairs:", len(keys), flush=True)
    rng = np.random.default_rng(seed)
    # calibration: same frame before and after HyperKvasir cleaning (positives) and nearest SUN
    # frame of another case under phash_full (hard negatives)
    raw, cl = P["hk_raw"], P["hk_r"]
    braw = {os.path.basename(p): p for p in raw}
    pos = [(braw[os.path.basename(p)], p) for p in rng.choice(cl, 2000, replace=False)]
    sun = P["sun"]; g = sun_case(sun)
    neg_nn = np.load(out / "neg_sun_crosscase_ham.npz")
    # recompute the partner index for a random subset of SUN frames (cheap, CPU)
    hs = np.load(out / "hash_sun.npz")["phash_full"]
    sub = rng.choice(len(sun), 2000, replace=False); neg = []
    for q in sub:
        d = popcount(hs ^ hs[q]); d[g == g[q]] = 99
        neg.append((sun[q], sun[int(d.argmin())]))
    jobs = [(P[e][q], P[p][i]) for e, p, q, i in keys] + pos + neg
    with Pool(workers) as pool:
        res = pool.map(verify_one, jobs, chunksize=16)
    n = len(keys)
    with open(out / "candidates_verified.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["eval", "pre", "eval_idx", "pre_idx", "metrics", "ssim", "eval_sd", "pre_sd",
                    "eval_path", "pre_path"])
        for (e, p, q, i), r in zip(keys, res[:n]):
            w.writerow([e, p, q, i, "+".join(cand[(e, p, q, i)]), f"{r[0]:.4f}", f"{r[1]:.2f}",
                        f"{r[2]:.2f}", P[e][q], P[p][i]])
    cal = {"pos_hk_raw_vs_clean_ssim": pct([r[0] for r in res[n:n + len(pos)]], (0, 1, 5, 10, 50, 95)),
           "neg_sun_crosscase_ssim": pct([r[0] for r in res[n + len(pos):]], (50, 95, 99, 99.9, 100)),
           "neg_sun_crosscase_sd": pct([r[1] for r in res[n + len(pos):]], (1, 5, 50))}
    (out / "ssim_calibration.json").write_text(json.dumps(cal, indent=1))
    print(json.dumps(cal, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["hash", "embed", "match", "verify"])
    ap.add_argument("--thr", type=json.loads, default='{"phash_full": 4, "phash_c": 4, "dhash_c": 4, "emb": 0.90}')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--ckpt", default="checkpoints/pretrained/vit_b/sup_in1k_augreg.pth")
    ap.add_argument("--cap-ham", type=int, default=12)
    ap.add_argument("--cap-cos", type=float, default=0.90)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "hash":
        stage_hash(a.out, a.sets, a.workers)
    elif a.stage == "embed":
        stage_embed(a.out, a.sets, a.ckpt, a.device, min(a.workers, 24))
    elif a.stage == "verify":
        stage_verify(a.out, a.workers, a.thr)
    elif a.stage == "match":
        stage_match(a.out, a.device, a.cap_ham, a.cap_cos)


if __name__ == "__main__":
    main()
