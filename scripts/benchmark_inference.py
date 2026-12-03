#!/usr/bin/env python
"""Inference cost of the fine-tuned ViT-B/16 classifiers (Reviewer 1, R1.4).

Measures, on one GPU:
  * parameters and forward FLOPs per 224x224 frame (torch.utils.flop_counter; 1 MAC = 2 FLOPs);
  * model latency and throughput: input already on the GPU, batch sizes 1, 16 and 128, three numeric
    modes (FP32 with TF32 disabled; FP32 with TF32 matmul/cuDNN enabled, the configuration of every
    evaluation in the paper; FP16 autocast). Timing with CUDA events around each forward pass after
    warm-up iterations, repeated in independent repetitions;
  * end-to-end single-frame latency: JPEG decode, resize to 224x224, normalisation (the evaluation
    transforms), host-to-device copy, forward pass, softmax and copy back, over SUN test frames.

Both classifier classes are timed: the MAE-initialised one (ViT_from_MAE, 12 of the 14 encoders) and the
supervised one (VisionTransformer_from_Any, SUP-IN1k and SUP-IN21k), each with fine-tuned weights of the
selected run of repetition 0, fold 0 (weights do not change the cost; the architecture is checked to be
identical for all 14 encoders). Results are written as JSON to --out.

Usage: CUDA_VISIBLE_DEVICES=1 python scripts/benchmark_inference.py --out <file.json>
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CV = ROOT / "checkpoints" / "classification" / "cv" / "geo"
ENCODERS = ["sup_in1k", "sup_imnet", "ssl_imnet", "ssl_imnet_99k_s0", "ssl_imnet_99k_s1", "ssl_colon_s0", "ssl_colon_s1",
            "ssl_colon_ssl4gie", "ssl_imnet_99k_rcp_s0", "ssl_imnet_99k_rcp_s1", "ssl_colon_rcp_s0", "ssl_colon_rcp_s1",
            "ssl_imnet_99k_np", "ssl_colon_np"]
SUPERVISED = {"sup_in1k", "sup_imnet"}


def checkpoint(model_key: str, r: int = 0, k: int = 0) -> Path:
    base = CV / f"r{r}" / f"f{k}" / model_key
    run = ROOT / (base / "selected_run").read_text().strip()
    seed = {0: 47, 1: 29, 2: 13}[r]
    return next(p for p in run.rglob(f"*_s{seed}.pth"))


def state_dict(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["model_state_dict"] if "model_state_dict" in payload else payload


def build(model_key: str):
    from colonoscopy_ssl_robustness.models import models
    if model_key in SUPERVISED:
        model = models.VisionTransformer_from_Any(True, 2, False, None, 768, 12, 12, "cls", ImageNet_weights=False)
    else:
        model = models.ViT_from_MAE(None, True, 2, False, None, embed_dim=768, depth=12, num_heads=12, out_token="cls")
    model.load_state_dict(state_dict(checkpoint(model_key)))
    return model.eval()


def architecture_signature(sd: dict) -> list:
    return sorted((k, tuple(v.shape)) for k, v in sd.items() if torch.is_tensor(v))


def count_flops(model, device) -> int:
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return int(fc.get_total_flops())


def set_mode(mode: str):
    tf32 = mode == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def time_model(model, device, batch: int, mode: str, warmup: int, iters: int, reps: int) -> dict:
    set_mode(mode)
    x = torch.randn(batch, 3, 224, 224, device=device)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    rep_medians, all_ms = [], []
    with torch.inference_mode():
        for _ in range(reps):
            for _ in range(warmup):
                with torch.autocast("cuda", dtype=torch.float16, enabled=mode == "fp16"):
                    model(x)
            torch.cuda.synchronize()
            for i in range(iters):
                starts[i].record()
                with torch.autocast("cuda", dtype=torch.float16, enabled=mode == "fp16"):
                    model(x)
                ends[i].record()
            torch.cuda.synchronize()
            ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
            rep_medians.append(statistics.median(ms))
            all_ms.extend(ms)
    a = np.array(all_ms)
    med = float(np.median(a))
    return dict(batch=batch, mode=mode, warmup=warmup, iters_per_rep=iters, reps=reps,
                latency_ms_median=med, latency_ms_p5=float(np.percentile(a, 5)), latency_ms_p95=float(np.percentile(a, 95)),
                latency_ms_rep_medians=rep_medians, frames_per_s=batch * 1000.0 / med,
                frames_per_s_rep_range=[batch * 1000.0 / max(rep_medians), batch * 1000.0 / min(rep_medians)])


def end_to_end(model, device, frames: list[Path], mode: str, warmup: int, reps: int) -> dict:
    from PIL import Image
    from colonoscopy_ssl_robustness.classification.data.transforms import ClassificationTransforms
    set_mode(mode)
    tf = ClassificationTransforms(stage="test")
    for p in frames:  # page cache: every frame read once before timing
        p.read_bytes()
    times, rep_medians = [], []
    with torch.inference_mode():
        for rep in range(reps + 1):
            this = []
            seq = frames[:warmup] if rep == 0 else frames
            for p in seq:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with Image.open(p) as im:
                    x = tf(im).unsqueeze(0).to(device, non_blocking=False)
                with torch.autocast("cuda", dtype=torch.float16, enabled=mode == "fp16"):
                    logits = model(x)
                prob = torch.softmax(logits.float(), dim=1)[0, 1].item()  # .item() synchronises
                this.append((time.perf_counter() - t0) * 1000.0)
            if rep > 0:
                times.extend(this)
                rep_medians.append(statistics.median(this))
    a = np.array(times)
    return dict(mode=mode, frames=len(frames), reps=reps, warmup=warmup, latency_ms_median=float(np.median(a)),
                latency_ms_p5=float(np.percentile(a, 5)), latency_ms_p95=float(np.percentile(a, 95)),
                latency_ms_rep_medians=rep_medians, frames_per_s=1000.0 / float(np.median(a)), last_prob=prob)


def environment(device) -> dict:
    q = "name,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.memory,pcie.link.gen.current,pcie.link.width.current"
    idx = torch.cuda.current_device()
    try:
        visible = subprocess.run(["bash", "-c", "echo ${CUDA_VISIBLE_DEVICES:-}"], capture_output=True, text=True).stdout.strip()
        smi_id = visible.split(",")[idx] if visible else str(idx)
        smi = subprocess.run(["nvidia-smi", f"--id={smi_id}", f"--query-gpu={q}", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        procs = subprocess.run(["nvidia-smi", f"--id={smi_id}", "--query-compute-apps=pid,process_name,used_memory",
                                "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        smi, procs = "", ""
    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
    except Exception:
        pass
    import timm
    return dict(gpu=torch.cuda.get_device_name(device), nvidia_smi=smi, compute_apps_before=procs, cpu=cpu,
                torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), timm=timm.__version__,
                python=platform.python_version(), cudnn_benchmark=torch.backends.cudnn.benchmark)


def gpu_state(smi_id: str) -> str:
    q = "temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu"
    return subprocess.run(["nvidia-smi", f"--id={smi_id}", f"--query-gpu={q}", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batches", default="1,16,128")
    ap.add_argument("--modes", default="fp32,tf32,fp16")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--e2e-frames", type=int, default=500)
    args = ap.parse_args()
    import os
    smi_id = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    result = dict(environment=environment(device), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    # Architecture check: every encoder's fine-tuned classifier has the same tensors (names differ by class only).
    # The MAE-initialised class keeps the unused, frozen sin-cos position table of the MAE decoder
    # (decoder_pos_embed, 1x197x512); it takes no part in the forward pass and is excluded here.
    sigs = {}
    for m in ENCODERS:
        sd = {k: v for k, v in state_dict(checkpoint(m)).items() if not k.startswith("decoder_")}
        sigs[m] = dict(n_params=int(sum(v.numel() for v in sd.values() if torch.is_tensor(v) and v.is_floating_point())),
                       shapes=sorted(tuple(v.shape) for v in sd.values() if torch.is_tensor(v)))
    ref = sigs[ENCODERS[0]]["shapes"]
    result["architecture"] = dict(
        n_params={m: s["n_params"] for m, s in sigs.items()},
        identical_tensor_shapes=all(s["shapes"] == ref for s in sigs.values()),
    )

    frames_root = Path(json.loads((ROOT / "data" / "roots.json").read_text())["sun"])
    import pandas as pd
    test = pd.read_csv(ROOT / "data_packs" / "sun_cv5_r0_f0" / "test.csv", usecols=["frame_path"])
    frames = [frames_root / p for p in test.frame_path.tolist()[: args.e2e_frames]]

    result["models"] = {}
    for key in ("ssl_colon_s0", "sup_in1k"):
        model = build(key).to(device)
        n_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("decoder_"))
        flops = count_flops(model, device)
        entry = dict(checkpoint=str(checkpoint(key).relative_to(ROOT)), class_=type(model).__name__, n_params=n_params,
                     gflops_per_frame=flops / 1e9, gmacs_per_frame=flops / 2e9, timings=[], end_to_end=[], gpu_state=[])
        for mode in args.modes.split(","):
            for b in (int(x) for x in args.batches.split(",")):
                iters = 200 if b == 1 else 100 if b <= 16 else 30
                entry["gpu_state"].append(dict(before=f"{mode} b{b}", state=gpu_state(smi_id)))
                entry["timings"].append(time_model(model, device, b, mode, warmup=50 if b < 128 else 10, iters=iters, reps=args.reps))
                print(key, entry["timings"][-1]["mode"], b, round(entry["timings"][-1]["latency_ms_median"], 3), "ms",
                      round(entry["timings"][-1]["frames_per_s"], 1), "fps", flush=True)
            entry["end_to_end"].append(end_to_end(model, device, frames, mode, warmup=50, reps=3))
            print(key, mode, "e2e", round(entry["end_to_end"][-1]["latency_ms_median"], 2), "ms", flush=True)
        entry["gpu_state"].append(dict(before="end", state=gpu_state(smi_id)))
        result["models"][key] = entry
        del model
        torch.cuda.empty_cache()
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
