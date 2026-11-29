#!/usr/bin/env python3
"""Launch MAE pretraining of ViT-B/16 on an image-folder corpus.

This helper wraps ``main_pretrain.py``. The corpus root is read with
``torchvision.datasets.ImageFolder`` without appending ``/train``, so it must
contain one level of subdirectories (e.g. ``<root>/images/*.jpg`` for a flat
HyperKvasir-unlabelled folder, or ``<root>/<synset>/*.JPEG`` for ImageNet).
The exact arguments of the released checkpoints are in
``scripts/pretrain/launch_mae.sh``.
"""

import argparse
import glob
import os
import subprocess
import sys
from typing import List


def _latest_ckpt(out_dir: str):
    ckpt_dir = os.path.join(out_dir, "ckpts")
    paths = sorted(glob.glob(os.path.join(ckpt_dir, "checkpoint-*.pth")))
    return paths[-1] if paths else None


def run(cmd: List[str]) -> None:
    """Run a subprocess and stream its output."""
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pretrain ViT-B/16 with MAE on an image-folder corpus"
    )
    parser.add_argument(
        "--data-root",
        required=True,
        help="ImageFolder root of the pretraining corpus",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join("checkpoints", "mae", "hyperkvasir_pretrain"),
        help="Directory to store checkpoints",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size per GPU",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=400,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--extra-args",
        default="",
        help="Additional arguments forwarded to main_pretrain.py",
    )
    parser.add_argument(
        "--log-dir",
        default=os.path.join("outputs", "mae", "hyperkvasir_pretrain"),
        help="Directory to store TensorBoard logs",
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="If set, resume from latest checkpoint in --output-dir/ckpts if present.",
    )
    parser.add_argument(
        "--save-freq-epochs",
        type=int,
        default=None,
        help="Forward to main_pretrain.py: save every N epochs.",
    )
    parser.add_argument(
        "--save-freq-mins",
        type=int,
        default=None,
        help="Forward to main_pretrain.py: also save every N minutes.",
    )
    args = parser.parse_args()

    script = os.path.join(os.path.dirname(__file__), "main_pretrain.py")
    extra = args.extra_args or ""
    if args.auto_resume:
        ckpt = _latest_ckpt(args.output_dir)
        if ckpt:
            extra = (extra + f" --resume {ckpt}").strip()

    if args.save_freq_epochs is not None:
        extra = (extra + f" --save-freq-epochs {args.save_freq_epochs}").strip()
    if args.save_freq_mins is not None:
        extra = (extra + f" --save-freq-mins {args.save_freq_mins}").strip()

    cmd = [
        sys.executable,
        script,
        "--model",
        "mae_vit_base_patch16",
        "--data_path",
        args.data_root,
        "--output_dir",
        args.output_dir,
        "--log_dir",
        os.path.join(args.log_dir, "tb"),
        "--batch_size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--no_train_dir",
    ] + extra.split()
    run(cmd)


if __name__ == "__main__":
    main()
