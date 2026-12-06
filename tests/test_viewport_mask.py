"""Opt-in viewport mask (deviation 19): default off must reproduce the unmasked pipeline exactly."""
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from colonoscopy_ssl_robustness.classification.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ClassificationTransforms,
)


def _image(seed=0, size=(300, 260)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8), mode="RGB")


def _reference(stage, policy, img):
    ops = [T.Resize((224, 224))]
    if stage == "train" and policy != "none":
        if policy == "full":
            ops += [T.ColorJitter(brightness=0.4, contrast=0.5, saturation=0.25, hue=0.01),
                    T.GaussianBlur((25, 25), sigma=(0.001, 2.0))]
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(180)]
    post = T.Compose([T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    return post(T.Compose(ops)(img.convert("RGB"))).float()


def test_default_off_equals_reference():
    for stage in ("train", "val", "test"):
        for policy in ("full", "geo", "none"):
            tf = ClassificationTransforms(stage=stage, augmentation_policy=policy)
            assert tf.viewport_mask is None and tf._mask is None
            for seed in range(3):
                img = _image(seed)
                torch.manual_seed(seed)
                got = tf(img)
                torch.manual_seed(seed)
                assert torch.equal(got, _reference(stage, policy, img))


def test_mask_applied_before_augmentation_and_perturbation(tmp_path):
    mask = np.zeros((224, 224), dtype=bool)
    mask[:20, :20] = True
    path = tmp_path / "m.npy"
    np.save(path, mask)
    img = Image.new("RGB", (300, 260), (200, 150, 100))
    tf = ClassificationTransforms(stage="test", viewport_mask=str(path), enable_perturbations=True)
    x = tf(img, row={"variant": "clean"})
    zero = torch.tensor([(0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]).view(3, 1)
    assert torch.allclose(x[:, mask], zero.expand(3, int(mask.sum())))
    assert not torch.allclose(x[:, ~mask][:, :5], zero.expand(3, 5))
    # full mask: rotation of an all-black frame stays black (mask precedes augmentation)
    np.save(path, np.ones((224, 224), dtype=bool))
    tr = ClassificationTransforms(stage="train", augmentation_policy="geo", viewport_mask=str(path))
    torch.manual_seed(0)
    y = tr(img)
    assert torch.allclose(y, zero.view(3, 1, 1).expand_as(y))
    assert len(tr.viewport_mask_sha256) == 64
