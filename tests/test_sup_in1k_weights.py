import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

WEIGHTS = ROOT / "checkpoints" / "pretrained" / "vit_b" / "sup_in1k_augreg.pth"
pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="SUP-IN1k weights not present")


def test_sup_in1k_loads_backbone_completely():
    from colonoscopy_ssl_robustness.models.models import VisionTransformer_from_Any

    model = VisionTransformer_from_Any(True, 2, False, None, 768, 12, 12, "cls", ImageNet_weights=False)
    state = torch.load(WEIGHTS, map_location="cpu")
    result = model.load_state_dict(state, strict=False)
    assert all(k.startswith("lin_head") or k.startswith("head") for k in result.missing_keys), result.missing_keys
    assert all(k.startswith("head.") for k in result.unexpected_keys), result.unexpected_keys
    loaded = {k for k in state if not k.startswith("head.")}
    own = set(model.state_dict())
    assert loaded <= own
    for prefix in ("blocks.", "patch_embed.", "pos_embed", "cls_token", "norm."):
        assert any(k.startswith(prefix) for k in loaded), prefix
