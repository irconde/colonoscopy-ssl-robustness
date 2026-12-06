import hashlib
import os

import torch
import torch.nn as nn

from functools import partial
from pathlib import Path

from colonoscopy_ssl_robustness._compat import ensure_torch_container_abcs

ensure_torch_container_abcs()

from timm.models.vision_transformer import VisionTransformer

try:  # timm 0.4.x (fine-tuning environment) provides the Flax .npz loader
    from timm.models.vision_transformer import _load_weights  # type: ignore
except ImportError:  # timm 0.3.2 (MAE pretraining environment) does not
    _load_weights = None

from .mae import models_mae

from .DPT_decoder import DPT_decoder


class VisionTransformer_from_Any(VisionTransformer):
    
    def _pos_embed(self, x):
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        return self.pos_drop(x)

    def __init__(
        self,
        head,
        num_classes,
        frozen,
        dense,
        embed_dim,
        depth,
        num_heads,
        out_token,
        ImageNet_weights=False,
    ):
        # qkv_bias and the LayerNorm epsilon are the timm 0.4.12 defaults (v2 runs), set
        # explicitly because timm 0.3.2 uses different ones (False / 1e-5).
        super().__init__(
            patch_size=16,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )

        if ImageNet_weights:
            weights_path, expected_sha256 = (
                ImageNet_weights
                if isinstance(ImageNet_weights, tuple)
                else (SUP_IMNET_DEFAULT_PATH, SUP_IMNET_SHA256)
            )
            self.load_pretrained(resolve_sup_imnet_weights(weights_path, expected_sha256))
        self.head = nn.Identity()

        self.head_bool = head
        if head:
            self.lin_head = nn.Linear(embed_dim, num_classes)
        self.frozen = frozen
        self.dense = dense

        if dense:
            self.decoder = DPT_decoder(num_classes=num_classes, dense=dense)
        self.out_token = out_token

    def load_pretrained(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)

        if checkpoint_path.suffix.lower() == ".npz":
            if _load_weights is None:
                raise RuntimeError(
                    "Loading .npz ViT weights needs timm>=0.4 (use the colonoscopy_ssl_robustness-ft environment)."
                )
            _load_weights(self, str(checkpoint_path))
            return

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = None

        if isinstance(checkpoint, dict):
            for key in (
                "state_dict",
                "model",
                "model_state",
                "weights",
                "params",
            ):
                candidate = checkpoint.get(key)
                if isinstance(candidate, dict):
                    state_dict = candidate
                    break
            if state_dict is None and all(
                isinstance(k, str) for k in checkpoint.keys()
            ):
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        if hasattr(state_dict, "state_dict"):
            state_dict = state_dict.state_dict()

        if not isinstance(state_dict, dict):
            print(
                f"Warning: unsupported checkpoint format for {checkpoint_path!s}: {type(checkpoint)}"
            )
            return

        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Missing keys when loading pretrained weights: {missing}")
        if unexpected:
            print(f"Unexpected keys when loading pretrained weights: {unexpected}")

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self._pos_embed(x)

        z = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if self.dense and i in [2, 5, 8, 11]:
                z.append(x)

        return z if self.dense else self.norm(x)

    def forward(self, x):
        x = self.forward_features(x)
        if self.dense:
            x = self.decoder(x)
        else:
            if self.out_token == "cls":
                x = x[:, 0]
            elif self.out_token == "spatial":
                x = x[:, 1:].mean(1)
            if self.head_bool:
                x = self.lin_head(x)
        return x


class ViT_from_MAE(models_mae.MaskedAutoencoderViT):
    def __init__(
        self,
        weight_path,
        head,
        num_classes,
        frozen,
        dense,
        embed_dim,
        depth,
        num_heads,
        out_token,
    ):
        super(ViT_from_MAE, self).__init__(
            patch_size=16,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            decoder_embed_dim=512,
            decoder_depth=8,
            decoder_num_heads=16,
            mlp_ratio=4,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )

        if weight_path is not None:
            weights = torch.load(weight_path, map_location="cpu", weights_only=False)["model"]
            self.load_my_state_dict(weights)
        del self.mask_token
        del self.decoder_embed
        del self.decoder_blocks
        del self.decoder_norm
        del self.decoder_pred

        self.head = head
        if head:
            self.lin_head = nn.Linear(embed_dim, num_classes)
        self.frozen = frozen
        self.dense = dense
        if dense:
            self.decoder = DPT_decoder(num_classes=num_classes, dense=dense)
        self.out_token = out_token

    def load_my_state_dict(self, state_dict):
        i = 0
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name not in own_state:
                continue
            own_state[name].copy_(param)
            i += 1
        print(f"Successfully loaded params for {i} items")

    def forward_encoder(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        z = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if self.dense and i in [2, 5, 8, 11]:
                z.append(x)

        return z if self.dense else self.norm(x)

    def forward(self, imgs):
        x = self.forward_encoder(imgs)
        if self.dense:
            x = self.decoder(x)
        else:
            if self.out_token == "cls":
                x = x[:, 0]
            elif self.out_token == "spatial":
                x = x[:, 1:].mean(1)
            if self.head:
                x = self.lin_head(x)
        return x


# SUP-imnet: AugReg ViT-B/16 (ImageNet-21k, fine-tuned on ImageNet-1k). Downloaded once from
# SUP_IMNET_URL into the local cache below; runs never download it again.
SUP_IMNET_URL = (
    "https://storage.googleapis.com/vit_models/augreg/"
    "B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz"
)
SUP_IMNET_DEFAULT_PATH = (
    "checkpoints/pretrained/vit_b/"
    "B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz"
)
SUP_IMNET_SHA256 = "ac104c0df8158c46754510e50495536fa6de9647e572e38b5659dc54f260b124"


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_sup_imnet_weights(path, expected_sha256=SUP_IMNET_SHA256) -> str:
    """Return the cached SUP-imnet weights after checking their SHA-256; never downloads."""

    weights = Path(os.path.expanduser(str(path)))
    if not weights.exists():
        raise FileNotFoundError(
            f"SUP-imnet weights not found at '{weights}'. Download them once from {SUP_IMNET_URL} "
            "into that path (see env/README.md)."
        )
    if expected_sha256:
        digest = _sha256(weights)
        if digest != expected_sha256:
            raise RuntimeError(
                f"SUP-imnet weights at '{weights}' have SHA-256 {digest}, expected {expected_sha256}."
            )
    return str(weights)


# ------------------------------------------------------------------------------------------------
# Fine-tuning protocol options of the reviewer-requested sensitivity analysis (deviation 17,
# docs/revision/sensitivity_protocol.md). With the defaults (drop_path 0, input_norm "imagenet") the
# model is unchanged, so every primary run is reproduced exactly.

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_NORMS = {"imagenet": (IMAGENET_MEAN, IMAGENET_STD), "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}


def _drop_path_module(rate: float) -> nn.Module:
    if rate <= 0.0:
        return nn.Identity()
    try:
        from timm.models.layers import DropPath
    except ImportError:  # newer timm
        from timm.layers import DropPath  # type: ignore
    return DropPath(rate)


def configure_finetune_extras(model: nn.Module, drop_path: float = 0.0, input_norm: str = "imagenet") -> nn.Module:
    """Apply stochastic depth and input statistics to a ViT encoder built by this module.

    drop_path: maximum stochastic-depth rate, increasing linearly over the blocks as in timm/MAE
        (block i gets drop_path * i / (depth - 1)). Active in train mode only.
    input_norm: statistics the encoder was pretrained with. The data pipeline always normalizes with
        the ImageNet mean and standard deviation; for "half" a forward pre-hook maps those inputs
        exactly to (x - 0.5) / 0.5, the normalization of the AugReg weights. The mapping has no
        parameters and does not change the state dict.
    """

    blocks = list(getattr(model, "blocks", []))
    if drop_path > 0.0:
        if not blocks:
            raise ValueError("drop_path needs a model with transformer blocks")
        rates = torch.linspace(0, float(drop_path), len(blocks)).tolist()
        for block, rate in zip(blocks, rates):
            if not hasattr(block, "drop_path"):
                raise ValueError("transformer block has no drop_path attribute")
            block.drop_path = _drop_path_module(rate)
    model.finetune_drop_path = float(drop_path)

    if input_norm not in INPUT_NORMS:
        raise ValueError(f"Unsupported input_norm '{input_norm}'; use one of {sorted(INPUT_NORMS)}")
    model.finetune_input_norm = input_norm
    if input_norm != "imagenet":
        mean, std = INPUT_NORMS[input_norm]
        # x_imagenet = (x01 - m_in) / s_in  ->  (x01 - m) / s = x_imagenet * s_in / s + (m_in - m) / s
        scale = torch.tensor([si / s for si, s in zip(IMAGENET_STD, std)]).view(1, 3, 1, 1)
        shift = torch.tensor([(mi - m) / s for mi, m, s in zip(IMAGENET_MEAN, mean, std)]).view(1, 3, 1, 1)
        model.register_buffer("input_renorm_scale", scale, persistent=False)
        model.register_buffer("input_renorm_shift", shift, persistent=False)

        def _renormalize(module, inputs):
            x = inputs[0]
            return (x * module.input_renorm_scale.to(x.dtype) + module.input_renorm_shift.to(x.dtype),) + tuple(inputs[1:])

        model.register_forward_pre_hook(_renormalize)
    return model
