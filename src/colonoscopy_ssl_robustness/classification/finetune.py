from __future__ import annotations

from typing import Any

import torch.nn as nn

__all__ = [
    "normalise_finetune_mode",
    "configure_finetune_parameters",
    "collect_finetune_param_groups",
]


def _clear_param_grad(param: nn.Parameter) -> None:
    """Zero and clear the gradient stored on ``param`` if present."""

    grad = getattr(param, "grad", None)
    if grad is None:
        return
    if grad.is_sparse:
        grad = grad.coalesce()
        values = grad._values()
        values.zero_()
    else:
        grad.zero_()
    param.grad = None


def normalise_finetune_mode(raw: Any, *, default: str = "full") -> str:
    """Resolve a user-specified fine-tuning regime into a canonical label."""

    valid_modes = {"none", "full", "head+1", "head+2"}

    if raw is None:
        mode = str(default).strip().lower()
    else:
        mode = str(raw).strip().lower()
    if not mode:
        mode = str(default).strip().lower()

    if mode not in valid_modes:
        raise ValueError(
            f"Unsupported fine-tuning mode '{raw}'. Expected one of {sorted(valid_modes)}."
        )

    return mode


def configure_finetune_parameters(model: nn.Module, mode: str) -> None:
    """Toggle ``requires_grad`` flags according to the desired fine-tuning regime."""

    resolved_mode = normalise_finetune_mode(mode, default="full")

    if resolved_mode == "full":
        for param in model.parameters():
            param.requires_grad_(True)
            _clear_param_grad(param)
    else:
        for param in model.parameters():
            param.requires_grad_(False)
            _clear_param_grad(param)

        head_modules: list[nn.Module] = []
        lin_head = getattr(model, "lin_head", None)
        if isinstance(lin_head, nn.Module):
            head_modules.append(lin_head)
        head_module = getattr(model, "head", None)
        if isinstance(head_module, nn.Module) and head_module is not lin_head:
            head_modules.append(head_module)

        for head in head_modules:
            for param in head.parameters():
                param.requires_grad_(True)
                _clear_param_grad(param)

        blocks = getattr(model, "blocks", None)
        if isinstance(blocks, (nn.ModuleList, list, tuple)) and len(blocks) > 0:
            tail_count = 0
            if resolved_mode == "head+1":
                tail_count = 1
            elif resolved_mode == "head+2":
                tail_count = 2

            if tail_count > 0:
                for block in list(blocks)[-tail_count:]:
                    for param in block.parameters():
                        param.requires_grad_(True)
                        _clear_param_grad(param)

    if hasattr(model, "frozen"):
        model.frozen = resolved_mode == "none"


def collect_finetune_param_groups(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Return parameter groups for classifier head vs. backbone layers."""

    head_modules: list[nn.Module] = []
    lin_head = getattr(model, "lin_head", None)
    if isinstance(lin_head, nn.Module):
        head_modules.append(lin_head)
    head_module = getattr(model, "head", None)
    if isinstance(head_module, nn.Module) and head_module is not lin_head:
        head_modules.append(head_module)

    head_params: list[nn.Parameter] = []
    head_param_ids: set[int] = set()
    for module in head_modules:
        for param in module.parameters(recurse=True):
            param_id = id(param)
            if param_id in head_param_ids:
                continue
            head_param_ids.add(param_id)
            head_params.append(param)

    backbone_params: list[nn.Parameter] = []
    for param in model.parameters():
        if id(param) in head_param_ids:
            continue
        backbone_params.append(param)

    if not head_params and backbone_params:
        # Fallback in case the model exposes a single classifier head module.
        head_params = backbone_params.copy()
        backbone_params = []

    return {"head": head_params, "backbone": backbone_params}


def layer_decay_param_groups(model: nn.Module, base_lr: float, layer_decay: float) -> list[dict]:
    """Layer-wise learning-rate decay groups for a ViT (BEiT/MAE convention, deviation 17).

    Layer ids: patch embedding, class token and position embedding 0, block i i + 1, everything
    after the blocks (final norm, head) depth + 1. The rate of layer l is
    base_lr * layer_decay ** (depth + 1 - l). Weight decay is left to the optimizer default, so it
    stays as in the primary protocol (applied to every parameter). Groups are ordered from the top
    layer down, so param_groups[0] carries the nominal rate (logged as "lr").
    """

    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise ValueError("layer decay needs a model with transformer blocks")
    depth = len(blocks)
    top = depth + 1

    def layer_id(name: str) -> int:
        if name in ("cls_token", "pos_embed", "dist_token") or name.startswith("patch_embed"):
            return 0
        if name.startswith("blocks."):
            return int(name.split(".")[1]) + 1
        return top

    groups: dict[int, list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        groups.setdefault(layer_id(name), []).append(param)
    out = []
    for lid in sorted(groups, reverse=True):
        scale = float(layer_decay) ** (top - lid)
        out.append({"params": groups[lid], "lr": float(base_lr) * scale, "lr_scale": scale, "name": f"layer{lid:02d}"})
    return out
