import sys
from pathlib import Path

import pytest
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from colonoscopy_ssl_robustness.classification.data.transforms import ClassificationTransforms


def _ops(policy, stage="train"):
    return ClassificationTransforms(stage=stage, augmentation_policy=policy)._pre_tensor.transforms


def test_full_matches_submitted_pipeline():
    ops = _ops("full")
    assert [type(op) for op in ops] == [
        T.Resize,
        T.ColorJitter,
        T.GaussianBlur,
        T.RandomHorizontalFlip,
        T.RandomVerticalFlip,
        T.RandomRotation,
    ]
    jitter, blur, rot = ops[1], ops[2], ops[5]
    assert (jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue) == (
        (0.6, 1.4),
        (0.5, 1.5),
        (0.75, 1.25),
        (-0.01, 0.01),
    )
    assert tuple(blur.kernel_size) == (25, 25) and tuple(blur.sigma) == (0.001, 2.0)
    assert tuple(rot.degrees) == (-180.0, 180.0) and rot.fill == 0


def test_default_policy_is_full():
    default = ClassificationTransforms(stage="train")._pre_tensor.transforms
    assert [type(op) for op in default] == [type(op) for op in _ops("full")]


def test_geo_drops_photometric_ops():
    assert [type(op) for op in _ops("geo")] == [
        T.Resize,
        T.RandomHorizontalFlip,
        T.RandomVerticalFlip,
        T.RandomRotation,
    ]


def test_none_and_eval_stages_only_resize():
    assert [type(op) for op in _ops("none")] == [T.Resize]
    for policy in ("full", "geo", "none"):
        for stage in ("val", "test"):
            assert [type(op) for op in _ops(policy, stage)] == [T.Resize]


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        ClassificationTransforms(stage="train", augmentation_policy="photometric")
