# SUP-IN1k encoder weights

Supervised ViT-B/16 trained on ImageNet-1k only, with the AugReg recipe (Steiner et al., "How to
train your ViT?"), the ImageNet-1k-only counterpart of the SUP-IN21k encoder
(`B_16-i21k-300ep-...-imagenet2012-...npz`, ImageNet-21k pretraining fine-tuned on ImageNet-1k).
DeiT weights are not used because their training includes random erasing, which resembles the
occlusion perturbations.

| Item | Value |
|---|---|
| Source | https://huggingface.co/timm/vit_base_patch16_224.augreg_in1k (`model.safetensors`, `config.json`) |
| `model.safetensors` | 346,284,714 bytes, SHA-256 678a1ce471be7da9822fe2508497a5bcf6da4c6802053151b232ba88a42c21a2 |
| Converted state dict | `checkpoints/pretrained/vit_b/sup_in1k_augreg.pth` (not versioned), 152 float32 tensors, SHA-256 acc5f0c28dc78589887c02ff3515bb5f621b815aa21099be3c3a8b720aa72400 |
| Conversion | safetensors header and buffers read with NumPy and saved with `torch.save` (no timm needed) |
| Config | `config/model/sup_in1k.yaml`, pretraining `ImageNet1k_class` |

`pretrained_cfg` of the release:

```json
{"tag": "augreg_in1k", "custom_load": true, "input_size": [3, 224, 224], "fixed_input_size": true,
 "interpolation": "bicubic", "crop_pct": 0.9, "crop_mode": "center", "mean": [0.5, 0.5, 0.5],
 "std": [0.5, 0.5, 0.5], "num_classes": 1000, "pool_size": null, "first_conv": "patch_embed.proj",
 "classifier": "head"}
```

Loading into the classification ViT: every backbone tensor (patch_embed, cls_token, pos_embed,
blocks, norm) loads by name; missing keys are only the new classification head (`lin_head.*`),
unexpected keys only the ImageNet head (`head.*`) (`tests/test_sup_in1k_weights.py`). As for all
encoders, inputs are normalised with the ImageNet mean and standard deviation of the fine-tuning
pipeline, not with the release's 0.5/0.5; the SUP-IN21k weights (same AugReg family, same 0.5/0.5
training normalisation) are used in the same way.
