"""Standardised image transforms and perturbation utilities for classification packs."""
from __future__ import annotations

import hmac
import hashlib
import io
import math
import random
from dataclasses import dataclass
from typing import Mapping, MutableMapping, Optional, Sequence

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import torch
from torchvision import transforms as T

IMAGENET_MEAN: Sequence[float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Sequence[float] = (0.229, 0.224, 0.225)
DEFAULT_HMAC_KEY = b"colonoscopy_ssl_robustness"


def _truthy(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _token_to_float(token: str) -> Optional[float]:
    token = token.strip().lower()
    if not token:
        return None
    token = token.replace("minus", "-")
    token = token.replace("neg", "-")
    token = token.replace("p", ".")
    try:
        return float(token)
    except ValueError:
        return None


def _parse_sigma(variant: str) -> Optional[float]:
    parts = variant.split("_")
    for part in reversed(parts):
        sigma = _token_to_float(part)
        if sigma is not None:
            return sigma
    return None


def _parse_quality(variant: str) -> Optional[int]:
    value = _parse_sigma(variant)
    if value is None:
        return None
    return int(round(value))


def _parse_bc(variant: str) -> tuple[Optional[float], Optional[float]]:
    brightness: Optional[float] = None
    contrast: Optional[float] = None
    for part in variant.split("_"):
        if part.startswith("b"):
            brightness = _token_to_float(part[1:])
        elif part.startswith("c"):
            contrast = _token_to_float(part[1:])
    return brightness, contrast


def _parse_occ(variant: str) -> Optional[float]:
    if "a" in variant:
        token = variant.split("a", 1)[1]
    else:
        token = variant.split("_")[-1]
    return _token_to_float(token)


def _apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    quality = max(1, min(int(quality), 100))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=False, subsampling=0)
    buffer.seek(0)
    degraded = Image.open(buffer)
    degraded.load()
    return degraded.convert("RGB")


def _apply_brightness_contrast(
    img: Image.Image, brightness: Optional[float], contrast: Optional[float]
) -> Image.Image:
    result = img
    if brightness is not None and brightness > 0:
        result = ImageEnhance.Brightness(result).enhance(brightness)
    if contrast is not None and contrast > 0:
        result = ImageEnhance.Contrast(result).enhance(contrast)
    return result


def _apply_occlusion(img: Image.Image, area_fraction: float, rng: random.Random) -> Image.Image:
    area_fraction = max(0.0, min(float(area_fraction), 1.0))
    if area_fraction <= 0:
        return img
    result = img.copy()
    width, height = result.size
    total_area = width * height
    occ_area = max(1.0, area_fraction * total_area)
    aspect = rng.uniform(0.5, 2.0)
    occ_w = int(round(math.sqrt(occ_area * aspect)))
    occ_h = int(round(math.sqrt(occ_area / aspect)))
    occ_w = max(1, min(width, occ_w))
    occ_h = max(1, min(height, occ_h))
    max_x = max(0, width - occ_w)
    max_y = max(0, height - occ_h)
    x0 = rng.randint(0, max_x) if max_x > 0 else 0
    y0 = rng.randint(0, max_y) if max_y > 0 else 0
    x1 = min(width, x0 + occ_w)
    y1 = min(height, y0 + occ_h)
    draw = ImageDraw.Draw(result)
    draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    return result


def _draw_stored_occlusion(img: Image.Image, spec: str) -> Image.Image:
    """Draw a precomputed rectangle ``x0,y0,x1,y1@size`` (inclusive corners on a size x size frame)."""

    coords, _, size_text = spec.partition("@")
    x0, y0, x1, y1 = (int(v) for v in coords.split(","))
    width, height = img.size
    size = int(size_text) if size_text else width
    if (width, height) != (size, size):
        sx, sy = width / float(size), height / float(size)
        x0, x1 = int(round(x0 * sx)), int(round(x1 * sx))
        y0, y1 = int(round(y0 * sy)), int(round(y1 * sy))
    result = img.copy()
    ImageDraw.Draw(result).rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    return result


def _box_region(spec: str, width: int, height: int) -> tuple[int, int, int, int]:
    """Pixel region of a stored rectangle ``x0,y0,x1,y1@size`` as drawn by ``_draw_stored_occlusion``.

    ``ImageDraw.rectangle`` fills the inclusive corners, clipped to the frame; the returned corners are
    inclusive and already clipped, so the region spans ``x1 - x0 + 1`` columns.
    """

    coords, _, size_text = spec.partition("@")
    x0, y0, x1, y1 = (int(v) for v in coords.split(","))
    size = int(size_text) if size_text else width
    if (width, height) != (size, size):
        sx, sy = width / float(size), height / float(size)
        x0, x1 = int(round(x0 * sx)), int(round(x1 * sx))
        y0, y1 = int(round(y0 * sy)), int(round(y1 * sy))
    return max(0, x0), max(0, y0), min(width - 1, x1), min(height - 1, y1)


def load_viewport_mask(path):
    """Boolean HxW array of viewport pixels to set to 0 (opt-in, ``--viewport-mask``) and its SHA-256."""

    import numpy as np

    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    mask = np.load(str(path))
    if mask.dtype != bool or mask.ndim != 2:
        raise ValueError(f"viewport mask {path} must be a 2-D boolean array")
    return mask, digest


def apply_viewport_mask(img: Image.Image, mask) -> Image.Image:
    import numpy as np

    arr = np.array(img, dtype=np.uint8)
    if arr.shape[:2] != mask.shape:
        raise ValueError(f"viewport mask shape {mask.shape} does not match image {arr.shape[:2]}")
    arr[mask] = 0
    return Image.fromarray(arr, mode="RGB")


def _fill_stored_box(img: Image.Image, spec: str, fill: str, row: Mapping[str, object], viewport_mask=None) -> Image.Image:
    """Fill the stored rectangle with the frame mean (``mean``) or a crop of a donor frame (``mucosa``)."""

    import numpy as np

    result = img.copy()
    x0, y0, x1, y1 = _box_region(spec, *result.size)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if fill == "mean":
        arr = np.asarray(result, dtype=np.float64)
        colour = tuple(int(round(v)) for v in arr.reshape(-1, 3).mean(axis=0))
        ImageDraw.Draw(result).rectangle([x0, y0, x1, y1], fill=colour)
        return result
    if fill == "mucosa":
        source = str(row.get("fill_source_abs") or "").strip()
        if not source:
            raise ValueError(f"occfill_mucosa row without a resolved donor frame: {row.get('frame_id')}")
        dx, dy = (int(v) for v in str(row["fill_box"]).partition("@")[0].split(","))
        with Image.open(source) as donor_img:
            donor = T.Resize(result.size[::-1])(donor_img.convert("RGB"))
        if viewport_mask is not None:
            donor = apply_viewport_mask(donor, viewport_mask)
        patch = donor.crop((dx, dy, dx + w, dy + h))
        if patch.size != (w, h):
            raise ValueError(f"donor crop out of range for {row.get('frame_id')}")
        result.paste(patch, (x0, y0))
        return result
    raise ValueError(f"unknown occlusion fill '{fill}'")


def motion_kernel(length: int, angle_deg: float):
    """Normalised linear motion-blur kernel of ``length`` px at ``angle_deg`` (L x L, bilinear splatting)."""

    import numpy as np

    length = int(length)
    kernel = np.zeros((length, length), dtype=np.float64)
    c = (length - 1) / 2.0
    theta = math.radians(float(angle_deg))
    for t in np.linspace(-c, c, 4 * length):
        x, y = c + t * math.cos(theta), c - t * math.sin(theta)
        ix, iy = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - ix, y - iy
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= ix + dx < length and 0 <= iy + dy < length:
                kernel[iy + dy, ix + dx] += wgt
    return kernel / kernel.sum()


def _apply_motion(img: Image.Image, length: int, angle_deg: float) -> Image.Image:
    import numpy as np
    from scipy.ndimage import convolve

    kernel = motion_kernel(length, angle_deg)
    arr = np.asarray(img, dtype=np.float64)
    out = np.stack([convolve(arr[..., ch], kernel, mode="reflect") for ch in range(arr.shape[2])], axis=-1)
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), mode="RGB")


def _num(row: Mapping[str, object], key: str) -> Optional[float]:
    value = row.get(key)
    if value in (None, "", -1, "-1", "-1.0"):
        return None
    return float(value)


def _apply_compound(img: Image.Image, row: Mapping[str, object]) -> Image.Image:
    """Phase 3 compound conditions, in a fixed order: blur, brightness/contrast, black box, JPEG."""

    sigma = _num(row, "blur_sigma")
    if sigma is not None and sigma > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
    brightness, contrast = _num(row, "brightness"), _num(row, "contrast")
    if brightness is not None or contrast is not None:
        img = _apply_brightness_contrast(img, brightness, contrast)
    box = str(row.get("occlusion_box") or "").strip()
    if box:
        img = _draw_stored_occlusion(img, box)
    quality = _num(row, "jpeg_q")
    if quality is not None:
        img = _apply_jpeg(img, int(round(quality)))
    return img


def _row_hmac_seed(row: Mapping[str, object], key: bytes) -> int:
    digest = hmac.new(
        key,
        "|".join(
            [
                str(row.get(field, ""))
                for field in (
                    "frame_path",
                    "frame_id",
                    "case_id",
                    "variant",
                    "perturbation_id",
                )
            ]
        ).encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


class PerRowPerturbations:
    """Apply deterministic perturbations based on metadata annotations."""

    def __init__(self, key: bytes = DEFAULT_HMAC_KEY, viewport_mask=None) -> None:
        self.key = key
        self.viewport_mask = viewport_mask

    def __call__(self, img: Image.Image, row: Mapping[str, object] | None) -> Image.Image:
        if not row:
            return img
        if not _truthy(row.get("render_in_pipeline", True)):
            return img
        variant = str(row.get("variant") or row.get("perturbation_id") or "").strip()
        if not variant or variant.lower() == "clean":
            return img
        rng_seed = row.get("rng_seed")
        seed = int(rng_seed) if rng_seed not in (None, "", -1, "-1") else _row_hmac_seed(row, self.key)
        rng = random.Random(seed)
        variant_lower = variant.lower()
        # Phase 3 kinds first: their ids share prefixes with the Phase 2 families ("occ", "bc").
        if variant_lower.startswith("cmp_"):
            return _apply_compound(img, row)
        if variant_lower.startswith("motion"):
            return _apply_motion(img, int(float(row["motion_length"])), float(row["motion_angle"]))
        if variant_lower.startswith("occfill_"):
            fill = variant_lower.split("_")[1]
            return _fill_stored_box(img, str(row["occlusion_box"]), fill, row, self.viewport_mask)
        if variant_lower.startswith("blur"):
            sigma = row.get("blur_sigma")
            sigma_val = float(sigma) if sigma not in (None, "", -1, "-1", "-1.0") else None
            if sigma_val is None:
                sigma_val = _parse_sigma(variant_lower)
            if sigma_val is None or sigma_val <= 0:
                return img
            return img.filter(ImageFilter.GaussianBlur(radius=float(sigma_val)))
        if variant_lower.startswith("jpeg"):
            quality = row.get("jpeg_q")
            quality_val = float(quality) if quality not in (None, "", -1, "-1") else None
            if quality_val is None:
                quality_val = _parse_quality(variant_lower)
            if quality_val is None:
                return img
            return _apply_jpeg(img, int(round(quality_val)))
        if variant_lower.startswith("bc"):
            brightness = row.get("brightness")
            contrast = row.get("contrast")
            brightness_val = (
                float(brightness)
                if brightness not in (None, "", -1, "-1", "-1.0")
                else None
            )
            contrast_val = (
                float(contrast)
                if contrast not in (None, "", -1, "-1", "-1.0")
                else None
            )
            parsed_b, parsed_c = _parse_bc(variant_lower)
            brightness_val = brightness_val if brightness_val is not None else parsed_b
            contrast_val = contrast_val if contrast_val is not None else parsed_c
            return _apply_brightness_contrast(img, brightness_val, contrast_val)
        if variant_lower.startswith("occ"):
            stored = str(row.get("occlusion_box") or "").strip()
            if stored:
                return _draw_stored_occlusion(img, stored)
            area = row.get("bbox_area_frac")
            area_val = float(area) if area not in (None, "", -1, "-1", "-1.0") else None
            if area_val is None:
                area_val = _parse_occ(variant_lower)
            if area_val is None or area_val <= 0:
                return img
            return _apply_occlusion(img, area_val, rng)
        return img


# Training augmentation policies: "full" (photometric + geometric, the submitted pipeline),
# "geo" (flips and rotation only) and "none" (resize only).
AUGMENTATION_POLICIES = ("full", "geo", "none")


@dataclass
class ClassificationTransforms:
    """Factory for standard train/val/test transforms with optional perturbations."""

    stage: str
    image_size: int = 224
    mean: Sequence[float] = IMAGENET_MEAN
    std: Sequence[float] = IMAGENET_STD
    enable_augmentations: Optional[bool] = None
    enable_perturbations: bool = False
    hmac_key: bytes = DEFAULT_HMAC_KEY
    augmentation_policy: str = "full"
    # Opt-in (deviation 19): path to a boolean image_size x image_size .npy; its pixels are set to 0
    # right after the resize, before training augmentation and before any test perturbation.
    viewport_mask: Optional[str] = None

    def __post_init__(self) -> None:
        stage = self.stage.lower()
        if stage not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported stage '{self.stage}'.")
        self.stage = stage
        policy = str(self.augmentation_policy or "full").lower()
        if policy not in AUGMENTATION_POLICIES:
            raise ValueError(f"Unsupported augmentation policy '{self.augmentation_policy}'.")
        self.augmentation_policy = policy
        if self.enable_augmentations is None:
            self.enable_augmentations = self.stage == "train"
        self._pre_tensor = self._build_pre_tensor()
        self._mask = None
        self.viewport_mask_sha256: Optional[str] = None
        if self.viewport_mask:
            self._mask, self.viewport_mask_sha256 = load_viewport_mask(self.viewport_mask)
            if self._mask.shape != (self.image_size, self.image_size):
                raise ValueError("viewport mask must be image_size x image_size")
            self._resize = self._pre_tensor.transforms[0]
            self._after_resize = T.Compose(self._pre_tensor.transforms[1:])
        self._post_tensor = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=self.mean, std=self.std),
            ]
        )
        self._perturber = (
            PerRowPerturbations(self.hmac_key, viewport_mask=self._mask) if self.enable_perturbations else None
        )

    def _build_pre_tensor(self) -> T.Compose:
        ops: list = [T.Resize((self.image_size, self.image_size))]
        if self.enable_augmentations and self.augmentation_policy != "none":
            if self.augmentation_policy == "full":
                ops.extend(
                    [
                        T.ColorJitter(brightness=0.4, contrast=0.5, saturation=0.25, hue=0.01),
                        T.GaussianBlur((25, 25), sigma=(0.001, 2.0)),
                    ]
                )
            ops.extend(
                [
                    T.RandomHorizontalFlip(),
                    T.RandomVerticalFlip(),
                    T.RandomRotation(180),
                ]
            )
        return T.Compose(ops)

    def __call__(self, img: Image.Image, row: Optional[Mapping[str, object]] = None) -> torch.Tensor:
        img = img.convert("RGB")
        if self._mask is None:
            img = self._pre_tensor(img)
        else:
            img = apply_viewport_mask(self._resize(img), self._mask)
            img = self._after_resize(img)
        if self._perturber is not None:
            img = self._perturber(img, row)
        tensor = self._post_tensor(img)
        return tensor.float()


__all__ = [
    "AUGMENTATION_POLICIES",
    "ClassificationTransforms",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "PerRowPerturbations",
]
