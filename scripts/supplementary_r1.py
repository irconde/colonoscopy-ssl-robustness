#!/usr/bin/env python
"""Supplementary figures and tables requested by Reviewer 1 (R1.10, R1.12, R1.14, R1.16).

Inputs are the stored outputs of the cross-validation grid (geo regime, best-validation-loss
checkpoint of the selected learning rate, frozen validation threshold), the fine-tuning logs and the
MAE pretraining logs. Nothing is re-evaluated. Outputs are written to --out (keep them out of this
repository).

  R1.12  ROC and precision-recall curves on the clean test folds; confusion matrices at the frozen
         threshold, clean and under the largest black occlusion (20% of the frame).
  R1.14  Fine-tuning training and validation loss (and validation AUROC) per epoch; MAE pretraining
         loss per epoch.
  R1.10  Training, validation and test metrics per encoder; validation loss of each candidate
         learning rate.
  R1.16  One frame under every perturbation at its largest severity; occlusion failure cases.

Usage: python scripts/supplementary_r1.py --out <dir> [--pretrain-root <dir>]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CV = ROOT / "checkpoints" / "classification" / "cv"
PACKS = ROOT / "data_packs"
REGIME = "geo"
CELLS = [(r, k) for r in range(3) for k in range(5)]
SEEDS = {0: 47, 1: 29, 2: 13}

# Encoder key -> (label, group, colour, line style). Colour follows the pretraining corpus/source.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
ENCODERS = {
    "sup_in1k": ("SUP-IN1k", "Supervised and public MAE", AQUA, "-"),
    "sup_imnet": ("SUP-IN21k", "Supervised and public MAE", VIOLET, "-"),
    "ssl_imnet": ("SSL-ImNet", "Supervised and public MAE", YELLOW, "-"),
    "ssl_imnet_99k_s0": ("SSL-ImNet-99k s0", "Submitted MAE recipe (pixel loss)", BLUE, "-"),
    "ssl_imnet_99k_s1": ("SSL-ImNet-99k s1", "Submitted MAE recipe (pixel loss)", BLUE, "--"),
    "ssl_colon_s0": ("SSL-Colon s0", "Submitted MAE recipe (pixel loss)", ORANGE, "-"),
    "ssl_colon_s1": ("SSL-Colon s1", "Submitted MAE recipe (pixel loss)", ORANGE, "--"),
    "ssl_colon_ssl4gie": ("SSL-Colon-SSL4GIE", "SSL4GIE MAE recipe", MAGENTA, "-"),
    "ssl_imnet_99k_rcp_s0": ("SSL-ImNet-99k-rcp s0", "SSL4GIE MAE recipe", BLUE, "-"),
    "ssl_imnet_99k_rcp_s1": ("SSL-ImNet-99k-rcp s1", "SSL4GIE MAE recipe", BLUE, "--"),
    "ssl_colon_rcp_s0": ("SSL-Colon-rcp s0", "SSL4GIE MAE recipe", ORANGE, "-"),
    "ssl_colon_rcp_s1": ("SSL-Colon-rcp s1", "SSL4GIE MAE recipe", ORANGE, "--"),
    "ssl_imnet_99k_np": ("SSL-ImNet-99k norm-pix", "Norm-pix MAE (supplementary)", BLUE, "-"),
    "ssl_colon_np": ("SSL-Colon norm-pix", "Norm-pix MAE (supplementary)", ORANGE, "-"),
}
GROUPS = list(dict.fromkeys(v[1] for v in ENCODERS.values()))
MAX_OCC = "occ_a0p20"


def label(m):
    return ENCODERS[m][0]


# ----------------------------------------------------------------------------------------------- io
def robustness_dir(m, r, k):
    return CV / REGIME / f"r{r}" / f"f{k}" / m / "robustness"


def cell_outputs(m, r, k) -> tuple[pd.DataFrame, float]:
    """Per-frame test outputs (Phase 2 pack) and the frozen validation threshold of one cell."""
    d = robustness_dir(m, r, k)
    out = pd.read_csv(next(d.rglob("*_test_outputs.csv")), usecols=["frame_id", "prob", "label", "pred"])
    cols = ["frame_id", "perturbation_id", "case_id", "recording_id", "polyp_coverage", "polyp_bboxes", "width",
            "height", "occlusion_box", "frame_path"]
    pack = pd.read_csv(PACKS / f"sun_cv5_r{r}_f{k}_perturb" / "test.csv", usecols=lambda c: c in cols,
                       dtype={"recording_id": str, "case_id": str}, low_memory=False)
    if len(out) != len(pack) or not (out.frame_id.values == pack.frame_id.values).all():
        raise ValueError(f"{d}: outputs do not match the pack")
    df = pd.concat([out, pack.drop(columns="frame_id")], axis=1)
    metrics = json.loads(next(p for p in d.rglob("*.metrics.json") if not p.name.endswith("_last.metrics.json")).read_text())
    tau = float(metrics["thresholds"]["primary"]["tau"])
    # The stored hard predictions must be the frozen-threshold predictions.
    if not ((df.prob >= tau).astype(int) == df.pred).all():
        raise ValueError(f"{d}: stored predictions disagree with tau={tau}")
    df["r"], df["k"], df["model"], df["tau"] = r, k, m, tau
    return df, tau


def load_frames(models) -> pd.DataFrame:
    parts = []
    for m in models:
        for r, k in CELLS:
            df, _ = cell_outputs(m, r, k)
            parts.append(df[df.perturbation_id.isin(["clean", MAX_OCC])])
    return pd.concat(parts, ignore_index=True)


EPOCH_RE = re.compile(r"\[epoch (\d+)\] train: loss=([0-9.eE+-]+).*\| val: loss=([0-9.eE+-]+), auprc=([0-9.eE+-]+), auroc=([0-9.eE+-]+)")


def selected_run(m, r, k) -> Path:
    base = CV / REGIME / f"r{r}" / f"f{k}" / m
    return ROOT / (base / "selected_run").read_text().strip()


def epoch_log(run: Path) -> pd.DataFrame:
    log = next(p for p in run.rglob("*.log") if "valauroc" not in p.name)
    rows = [dict(epoch=int(a), train_loss=float(b), val_loss=float(c), val_auprc=float(d), val_auroc=float(e))
            for a, b, c, d, e in EPOCH_RE.findall(log.read_text(errors="replace"))]
    return pd.DataFrame(rows)


def run_metrics(run: Path) -> dict:
    p = next(p for p in run.rglob("*.metrics.json") if not p.name.endswith(("_last.metrics.json", "_valauroc.metrics.json")))
    return json.loads(p.read_text())


# ------------------------------------------------------------------------------------------ metrics
def binary_metrics(y, prob, pred) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    rec = tp / (tp + fn); spec = tn / (tn + fp); prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn)
    return dict(auroc=roc_auc_score(y, prob), auprc=average_precision_score(y, prob), f1=f1, recall=rec,
                specificity=spec, precision=prec, balanced_accuracy=(rec + spec) / 2, tp=tp, fn=fn, fp=fp, tn=tn)


def msd(x):
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"


# -------------------------------------------------------------------------------------- R1.10 tables
def tables_r110(models, frames, out: Path):
    rows, lr_rows = [], []
    for m in models:
        for r, k in CELLS:
            run = selected_run(m, r, k)
            met = run_metrics(run)
            ep = epoch_log(run)
            sel_epoch = int(met["epoch"])
            v = met["val"]
            t = frames[(frames.model == m) & (frames.r == r) & (frames.k == k) & (frames.perturbation_id == "clean")]
            tm = binary_metrics(t.label.values, t.prob.values, t.pred.values)
            rows.append(dict(model=m, r=r, k=k, lr=float((run.name)[2:]), selected_epoch=sel_epoch,
                             epochs_run=int(ep.epoch.max()),
                             train_loss=float(ep.loc[ep.epoch == sel_epoch, "train_loss"].iloc[0]),
                             val_loss=float(v["loss"]), val_auroc=float(v["auroc"]), val_auprc=float(v["auprc"]),
                             val_f1=float(v["f1"]), val_recall=float(v["recall"]), val_specificity=float(v["specificity"]),
                             **{f"test_{a}": b for a, b in tm.items()}))
            base = CV / REGIME / f"r{r}" / f"f{k}" / m
            if not (base / "lr_source").exists():  # the encoder selected its own rate
                for cand in sorted(base.glob("lr*")):
                    if cand.is_dir():
                        cm = run_metrics(cand)
                        lr_rows.append(dict(model=m, r=r, k=k, lr=float(cand.name[2:]), val_loss=float(cm["val"]["loss"]),
                                            selected=cand.name == run.name))
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "r1_10_cells.csv", index=False)
    lr = pd.DataFrame(lr_rows)
    lr.to_csv(out / "r1_6_lr_candidates.csv", index=False)

    lines = ["| Encoder | Selected epoch | Train loss | Val loss | Val AUROC | Val AUPRC | Val F1* | Test AUROC | Test AUPRC | Test F1 | Test recall | Test specificity |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        c = cells[cells.model == m]
        lines.append("| " + " | ".join([label(m), f"{c.selected_epoch.median():.0f} ({c.selected_epoch.min()}-{c.selected_epoch.max()})",
                                         msd(c.train_loss), msd(c.val_loss), msd(c.val_auroc), msd(c.val_auprc), msd(c.val_f1),
                                         msd(c.test_auroc), msd(c.test_auprc), msd(c.test_f1), msd(c.test_recall),
                                         msd(c.test_specificity)]) + " |")
    lr_lines = ["| Encoder | Val loss, lr 2.5e-4 | Val loss, lr 5e-4 | Val loss, lr 1e-3 | Cells selecting 2.5e-4 / 5e-4 / 1e-3 |", "|---|---|---|---|---|"]
    for m in models:
        c = lr[lr.model == m]
        if c.empty:
            continue
        cnt = cells[cells.model == m].lr.value_counts()
        lr_lines.append("| " + " | ".join([label(m)] + [msd(c[c.lr == x].val_loss) for x in (0.00025, 0.0005, 0.001)]
                                          + [" / ".join(str(int(cnt.get(x, 0))) for x in (0.00025, 0.0005, 0.001))]) + " |")
    reuse = {m: (CV / REGIME / "r0" / "f0" / m / "lr_source").read_text().strip() for m in models
             if (CV / REGIME / "r0" / "f0" / m / "lr_source").exists()}
    return lines, lr_lines, reuse, cells


# --------------------------------------------------------------------------------------- R1.12 plots
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "lines.linewidth": 1.4,
                         "savefig.dpi": 300, "font.family": "DejaVu Sans"})
    return plt


SHORT = {"Supervised and public MAE": "Supervised, public MAE", "Submitted MAE recipe (pixel loss)": "Submitted MAE recipe",
         "SSL4GIE MAE recipe": "SSL4GIE MAE recipe", "Norm-pix MAE (supplementary)": "Norm-pix MAE"}


def curves(frames, models, out: Path):
    """Vertical averaging over the 15 cells (Fawcett 2006): mean curve, interquartile band across cells."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    plt = setup_mpl()
    fpr_grid = np.logspace(np.log10(1 / 660), 0, 400)
    rec_grid = np.linspace(0, 1, 401)
    fig, axes = plt.subplots(2, len(GROUPS), figsize=(7.2, 6.2), sharey="row")
    summary = []
    for g, group in enumerate(GROUPS):
        for m in [m for m in models if ENCODERS[m][1] == group]:
            tprs, precs, aucs, aps = [], [], [], []
            for r, k in CELLS:
                t = frames[(frames.model == m) & (frames.r == r) & (frames.k == k) & (frames.perturbation_id == "clean")]
                f, tp, _ = roc_curve(t.label, t.prob)
                tprs.append(np.interp(fpr_grid, f, tp))
                p, rc, _ = precision_recall_curve(t.label, t.prob)
                # precision of the operating point with the largest precision among those reaching each recall
                order = np.argsort(rc, kind="stable")
                rc_s, p_s = rc[order], np.maximum.accumulate(p[order][::-1])[::-1]
                idx = np.searchsorted(rc_s, rec_grid, side="left").clip(max=len(rc_s) - 1)
                precs.append(p_s[idx])
                aucs.append(roc_auc_score(t.label, t.prob)); aps.append(average_precision_score(t.label, t.prob))
            tprs, precs = np.array(tprs), np.array(precs)
            _, _, col, ls = ENCODERS[m]
            summary.append(dict(model=m, auroc_mean=np.mean(aucs), auroc_sd=np.std(aucs, ddof=1), ap_mean=np.mean(aps), ap_sd=np.std(aps, ddof=1)))
            axes[0, g].plot(fpr_grid, tprs.mean(0), color=col, ls=ls)
            axes[0, g].fill_between(fpr_grid, *np.percentile(tprs, [25, 75], axis=0), color=col, alpha=0.12, lw=0)
            axes[1, g].plot(rec_grid, precs.mean(0), color=col, ls=ls, label=f"{label(m)}\n  {np.mean(aucs):.3f} / {np.mean(aps):.3f}")
            axes[1, g].fill_between(rec_grid, *np.percentile(precs, [25, 75], axis=0), color=col, alpha=0.12, lw=0)
        axes[0, g].set_title(SHORT[group], loc="left")
        axes[0, g].set_xscale("log"); axes[0, g].set_xlim(1 / 660, 1); axes[0, g].set_ylim(0.5, 1.005)
        axes[0, g].set_xlabel("False-positive rate (log)")
        axes[1, g].set_xlim(0.5, 1); axes[1, g].set_ylim(0.8, 1.005); axes[1, g].set_xlabel("Recall")
        axes[1, g].legend(loc="upper left", bbox_to_anchor=(-0.08, -0.28), frameon=False, fontsize=5.8, handlelength=1.8,
                          title="mean AUROC / AP", title_fontsize=5.8, alignment="left")
    axes[0, 0].set_ylabel("True-positive rate"); axes[1, 0].set_ylabel("Precision")
    fig.subplots_adjust(left=0.08, right=0.975, top=0.95, bottom=0.30, wspace=0.18, hspace=0.42)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figS_r1_12_roc_pr.{ext}")
    plt.close(fig)
    pd.DataFrame(summary).to_csv(out / "r1_12_curve_summary.csv", index=False)


def confusion(frames, models, out: Path):
    plt = setup_mpl()
    rows = []
    for m in models:
        for cond in ("clean", MAX_OCC):
            for r in range(3):
                t = frames[(frames.model == m) & (frames.r == r) & (frames.perturbation_id == cond)]
                bm = binary_metrics(t.label.values, t.prob.values, t.pred.values)
                rows.append(dict(model=m, condition=cond, r=r, n=len(t), **{x: bm[x] for x in ("tp", "fn", "fp", "tn", "recall", "specificity")}))
    cm = pd.DataFrame(rows)
    cm.to_csv(out / "r1_12_confusion_per_repetition.csv", index=False)
    agg = cm.groupby(["model", "condition"], sort=False).agg(tp=("tp", "mean"), fn=("fn", "mean"), fp=("fp", "mean"), tn=("tn", "mean"),
                                                              rec=("recall", "mean"), rec_min=("recall", "min"), rec_max=("recall", "max"),
                                                              spec=("specificity", "mean"), spec_min=("specificity", "min"),
                                                              spec_max=("specificity", "max")).reset_index()
    lines = ["| Encoder | Condition | TP | FN | FP | TN | Recall (range) | Specificity (range) |", "|---|---|---|---|---|---|---|---|"]
    for _, a in agg.iterrows():
        cname = "clean" if a.condition == "clean" else "occlusion 20%"
        lines.append(f"| {label(a.model)} | {cname} | {a.tp:.0f} | {a.fn:.0f} | {a.fp:.0f} | {a.tn:.0f} | "
                     f"{a.rec:.3f} ({a.rec_min:.3f}-{a.rec_max:.3f}) | {a.spec:.3f} ({a.spec_min:.3f}-{a.spec_max:.3f}) |")

    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
    ncol = 4
    nrow = int(np.ceil(len(models) / 2))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.45 * nrow + 0.3))
    for i, m in enumerate(models):
        for j, cond in enumerate(("clean", MAX_OCC)):
            ax = axes[i // 2, (i % 2) * 2 + j]
            a = agg[(agg.model == m) & (agg.condition == cond)].iloc[0]
            mat = np.array([[a.tp, a.fn], [a.fp, a.tn]])
            rates = mat / mat.sum(1, keepdims=True)
            ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
            for (y, x), v in np.ndenumerate(mat):
                ax.text(x, y, f"{v:.0f}\n{rates[y, x]:.1%}", ha="center", va="center", fontsize=6,
                        color="white" if rates[y, x] > 0.6 else "#1a1a19")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.grid(False)
            ax.set_xticklabels(["pred +", "pred −"], fontsize=6); ax.set_yticklabels(["polyp", "no polyp"], fontsize=6)
            ax.tick_params(length=0)
            ax.set_title(f"{label(m)}\n{'clean' if cond == 'clean' else 'occlusion 20%'}", fontsize=6.5)
            for s in ax.spines.values():
                s.set_visible(False)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figS_r1_12_confusion.{ext}")
    plt.close(fig)
    return lines, agg


# --------------------------------------------------------------------------------------- R1.14 plots
def loss_curves(models, out: Path):
    plt = setup_mpl()
    logs = []
    for m in models:
        for r, k in CELLS:
            run = selected_run(m, r, k)
            ep = epoch_log(run)
            ep["model"], ep["r"], ep["k"], ep["selected_epoch"] = m, r, k, int(run_metrics(run)["epoch"])
            logs.append(ep)
    logs = pd.concat(logs, ignore_index=True)
    logs.to_csv(out / "r1_14_finetune_epochs.csv", index=False)
    for metric, ylabel, fname, ylim in (("loss", "Cross-entropy loss (log)", "figS_r1_14_finetune_loss", (0.003, 3)),
                                        ("val_auroc", "Validation AUROC", "figS_r1_14_finetune_val_auroc", (0.8, 1.0))):
        ncol = 4
        nrow = int(np.ceil(len(models) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.55 * nrow + 0.4), sharex=True, sharey=True)
        for i, m in enumerate(models):
            ax = axes.flat[i]
            for (r, k), e in logs[logs.model == m].groupby(["r", "k"]):
                if metric == "loss":
                    ax.plot(e.epoch, e.train_loss, color=AQUA, lw=0.7, alpha=0.55)
                    ax.plot(e.epoch, e.val_loss, color=ORANGE, lw=0.7, alpha=0.55)
                    s = e[e.epoch == e.selected_epoch]
                    ax.plot(s.epoch, s.val_loss, "o", ms=2.5, color="#1a1a19", zorder=3)
                else:
                    ax.plot(e.epoch, e.val_auroc, color=BLUE, lw=0.7, alpha=0.55)
                    s = e[e.epoch == e.selected_epoch]
                    ax.plot(s.epoch, s.val_auroc, "o", ms=2.5, color="#1a1a19", zorder=3)
            sub = logs[logs.model == m]
            cnt = sub.groupby("epoch").size()
            keep = cnt[cnt >= 8].index  # median only while at least 8 of the 15 cells are still training
            med = sub[sub.epoch.isin(keep)].groupby("epoch").median(numeric_only=True)
            if metric == "loss":
                ax.plot(med.index, med.train_loss, color="#0d6b4a", lw=1.5)
                ax.plot(med.index, med.val_loss, color="#a8380c", lw=1.5)
                ax.set_yscale("log")
            else:
                ax.plot(med.index, med.val_auroc, color="#104281", lw=1.5)
            ax.set_title(label(m), loc="left", fontsize=7)
            ax.set_ylim(*ylim)
            ax.tick_params(labelbottom=True)
        for ax in axes.flat[len(models):]:
            ax.axis("off")
        from matplotlib.lines import Line2D
        handles = ([Line2D([], [], color=AQUA, lw=0.8, label="training, per cell"), Line2D([], [], color="#0d6b4a", lw=1.5, label="training, median"),
                    Line2D([], [], color=ORANGE, lw=0.8, label="validation, per cell"), Line2D([], [], color="#a8380c", lw=1.5, label="validation, median")]
                   if metric == "loss" else [Line2D([], [], color=BLUE, lw=0.8, label="per cell"), Line2D([], [], color="#104281", lw=1.5, label="median")])
        handles.append(Line2D([], [], marker="o", ls="", color="#1a1a19", ms=3, label="selected checkpoint"))
        axes.flat[-1].legend(handles=handles, loc="center", frameon=False, fontsize=6.5)
        for i in range(len(models)):
            if i + ncol >= len(models):
                axes.flat[i].set_xlabel("Epoch")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{fname}.{ext}")
        plt.close(fig)
    return logs


PRETRAIN_RUNS = {  # run directory -> (encoder key, loss target)
    "mae_sslcolon_r": ("ssl_colon_s0", "pixel"), "mae_sslcolon_r_s1": ("ssl_colon_s1", "pixel"),
    "mae_imnet_matched": ("ssl_imnet_99k_s0", "pixel"), "mae_imnet_matched_s1": ("ssl_imnet_99k_s1", "pixel"),
    "mae_hyperkvasir_np": ("ssl_colon_np", "norm-pix"), "mae_imagenet99k_np": ("ssl_imnet_99k_np", "norm-pix"),
    "mae_hyperkvasir_rcp_s0": ("ssl_colon_rcp_s0", "norm-pix"), "mae_hyperkvasir_rcp_s1": ("ssl_colon_rcp_s1", "norm-pix"),
    "mae_imagenet99k_rcp_s0": ("ssl_imnet_99k_rcp_s0", "norm-pix"), "mae_imagenet99k_rcp_s1": ("ssl_imnet_99k_rcp_s1", "norm-pix"),
}


def pretrain_curves(root: Path, out: Path):
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    panels = {"Submitted recipe (pixel loss)": [], "Norm-pix, submitted optimisation": [], "SSL4GIE recipe (norm-pix)": []}
    rows = []
    for run, (m, _) in PRETRAIN_RUNS.items():
        log = [json.loads(x) for x in (root / run / "ckpts" / "log.txt").read_text().splitlines() if x.strip()]
        df = pd.DataFrame(log)
        df["model"] = m
        rows.append(df)
        key = ("SSL4GIE recipe (norm-pix)" if "rcp" in m else "Norm-pix, submitted optimisation" if m.endswith("_np")
               else "Submitted recipe (pixel loss)")
        panels[key].append((m, df))
    for ax, (title, runs) in zip(axes, panels.items()):
        for m, df in runs:
            _, _, col, ls = ENCODERS[m]
            ax.plot(df.epoch, df.train_loss, color=col, ls=ls, lw=1.1, label=label(m))
        ax.set_title(title, loc="left", fontsize=7.5); ax.set_xlabel("Epoch"); ax.set_yscale("log")
        from matplotlib.ticker import FormatStrFormatter, LogLocator
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2g")); ax.yaxis.set_minor_formatter(FormatStrFormatter(""))
        ax.legend(frameon=False, fontsize=6.5)
    axes[0].set_ylabel("MAE training loss (log scale)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figS_r1_14_pretrain_loss.{ext}")
    plt.close(fig)
    pd.concat(rows).to_csv(out / "r1_14_pretrain_epochs.csv", index=False)


# -------------------------------------------------------------------------------------- R1.16 images
def _row_dict(row: pd.Series) -> dict:
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()}


def render(row: pd.Series, sun_root: Path):
    """The 224x224 test input exactly as the evaluation pipeline builds it (before normalisation)."""
    from PIL import Image
    from colonoscopy_ssl_robustness.classification.data.transforms import ClassificationTransforms, PerRowPerturbations
    tf = ClassificationTransforms(stage="test", enable_perturbations=False)
    d = _row_dict(row)
    if d.get("fill_source_path"):
        d["fill_source_abs"] = str(sun_root / d["fill_source_path"])
    with Image.open(sun_root / row.frame_path) as im:
        img = tf._pre_tensor(im.convert("RGB"))
    return PerRowPerturbations()(img, d)


def polyp_boxes_224(row):
    s = str(row.polyp_bboxes or "")
    boxes = []
    for part in s.split(";"):
        v = [float(x) for x in part.split(",") if x.strip()]
        if len(v) == 4:
            x, y, w, h = v
            sx, sy = 224 / float(row.width), 224 / float(row.height)
            boxes.append((x * sx, y * sy, w * sx, h * sy))
    return boxes


SHOW = [("clean", "Clean", "p2"), ("blur_sigma_2p0", "Gaussian blur\nσ 2.0", "p2"), ("blur_sigma_4p0", "Gaussian blur\nσ 4.0", "p3"),
        ("motion_l25", "Motion blur\n25 px", "p3"), ("jpeg_q_30", "JPEG\nquality 30", "p2"),
        ("bc_b0p6_c0p6", "Brightness 0.6,\ncontrast 0.6", "p2"), ("bc_b0p4_c0p4", "Brightness 0.4,\ncontrast 0.4", "p3"),
        ("occ_a0p20", "Black occlusion\n20%", "p2"), ("occ_avoid_a0p20", "Polyp-avoiding\nocclusion 20%", "p2"),
        ("occfill_mean_a0p20", "Mean-fill\nocclusion 20%", "p3"), ("occfill_mucosa_a0p20", "Mucosa-fill\nocclusion 20%", "p3"),
        ("cmp_blur1p0_jpeg50", "Blur σ 1.0\n+ JPEG 50", "p3"), ("cmp_b0p6_jpeg50", "Brightness 0.6\n+ JPEG 50", "p3"),
        ("cmp_blur1p0_occ0p10", "Blur σ 1.0\n+ occlusion 10%", "p3")]


def pack_rows(r, k):
    p2 = pd.read_csv(PACKS / f"sun_cv5_r{r}_f{k}_perturb" / "test.csv", low_memory=False)
    p3 = pd.read_csv(PACKS / f"sun_cv5_r{r}_f{k}_perturb3" / "test.csv", low_memory=False)
    return {"p2": p2, "p3": p3}


def draw_boxes(ax, row, color="#1baf7a"):
    import matplotlib.patches as patches
    for x, y, w, h in polyp_boxes_224(row):
        ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, ec=color, lw=1.0, ls="--"))


def perturbation_gallery(frames, sun_root: Path, out: Path):
    plt = setup_mpl()
    # Example frame: the positive test frame of repetition 0, fold 0 whose polyp box is closest to 10% of the
    # frame area and lies away from the borders (deterministic choice; no model output involved).
    packs = pack_rows(0, 0)
    clean = packs["p2"][(packs["p2"].perturbation_id == "clean") & (packs["p2"].label == 1)].copy()
    area = clean.apply(lambda r: sum(w * h for _, _, w, h in polyp_boxes_224(r)) / 224 ** 2, axis=1)
    clean = clean.assign(area=area, d=(area - 0.10).abs()).sort_values(["d", "frame_id"])
    fid = clean.iloc[0].frame_id
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 5.4))
    for ax, (pid, title, src) in zip(axes.flat, SHOW):
        row = packs[src][(packs[src].frame_id == fid) & (packs[src].perturbation_id == pid)].iloc[0]
        ax.imshow(render(row, sun_root)); ax.set_title(title, fontsize=6.5); ax.axis("off")
        draw_boxes(ax, row)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.05, 0.5, "Dashed box:\nannotated polyp\n(not part of the\nmodel input)",
                       fontsize=6.5, va="center", transform=axes.flat[-1].transAxes)
    fig.tight_layout(h_pad=1.2, w_pad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figS_r1_16_perturbations.{ext}")
    plt.close(fig)
    return fid


def failure_cases(frames, sun_root: Path, out: Path, focus="ssl_colon_s0",
                  show=("sup_in1k", "ssl_imnet_99k_s0", "ssl_colon_s0", "ssl_colon_rcp_s0")):
    """Occlusion failures of the focus encoder, chosen by a fixed rule from repetition 0.

    Three kinds: (a) polyp frame, polyp fully visible (coverage 0) but missed under occlusion;
    (b) polyp frame missed with the polyp mostly covered (coverage > 0.5); (c) no-polyp frame called
    positive under occlusion. Each is correctly classified on the clean frame by the focus encoder, and
    the one with the largest rise (c) or fall (a, b) of the focus encoder's probability is shown.
    """
    plt = setup_mpl()
    f = frames[(frames.r == 0)]
    piv = f.pivot_table(index=["frame_id", "k"], columns=["model", "perturbation_id"], values="prob")
    tau = f.groupby(["model", "k"]).tau.first()
    meta = f[(f.model == focus) & (f.perturbation_id == MAX_OCC)].set_index(["frame_id", "k"])
    clean_ok, occ = [], []
    sel = []
    for kind, cond in (("a", lambda m: (m.label == 1) & (m.polyp_coverage == 0)),
                       ("b", lambda m: (m.label == 1) & (m.polyp_coverage > 0.5)),
                       ("c", lambda m: m.label == 0)):
        cand = meta[cond(meta)].copy()
        t = np.array([tau[(focus, k)] for _, k in cand.index])
        pc = piv.loc[cand.index, (focus, "clean")].values
        po = piv.loc[cand.index, (focus, MAX_OCC)].values
        lab = cand.label.values
        ok_clean = (pc >= t) == (lab == 1)
        wrong_occ = (po >= t) != (lab == 1)
        cand = cand.assign(delta=np.abs(po - pc))[ok_clean & wrong_occ]
        if cand.empty:
            continue
        idx = cand.sort_values(["delta"], ascending=False).index[0]
        sel.append((kind, idx))
    records = []
    fig, axes = plt.subplots(len(sel), 4, figsize=(7.2, 2.0 * len(sel)), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    axes = np.atleast_2d(axes)
    titles = {"a": "Polyp visible, missed under occlusion", "b": "Polyp covered, missed", "c": "No polyp, false positive under occlusion"}
    for i, (kind, (fid, k)) in enumerate(sel):
        packs = pack_rows(0, k)
        conds = [("clean", "p2", "Clean"), (MAX_OCC, "p2", "Black occlusion 20%"), ("occfill_mean_a0p20", "p3", "Mean fill, same box")]
        boxes = {pid: str(packs[src][(packs[src].frame_id == fid) & (packs[src].perturbation_id == pid)].iloc[0].occlusion_box)
                 for pid, src, _ in conds[1:]}
        if len(set(boxes.values())) != 1:
            raise ValueError(f"{fid}: black and mean-fill boxes differ: {boxes}")
        for j, (pid, src, ttl) in enumerate(conds):
            row = packs[src][(packs[src].frame_id == fid) & (packs[src].perturbation_id == pid)].iloc[0]
            ax = axes[i, j]
            ax.imshow(render(row, sun_root)); ax.axis("off"); ax.set_title(ttl, fontsize=6.5)
            draw_boxes(ax, row)
        # probabilities of the shown encoders on the three conditions
        p3 = load_p3_probs(show, 0, k, fid)
        txt = [f"({chr(97 + i)}) {titles[kind]}", f"{fid.split('/')[-1]}, fold {k}", ""]
        txt.append(f"{'Encoder':<16}{'clean':>7}{'black':>7}{'mean':>7}{'τ':>7}")
        for m in show:
            pc, po = piv.loc[(fid, k), (m, "clean")], piv.loc[(fid, k), (m, MAX_OCC)]
            pm = p3.get(m, float("nan"))
            txt.append(f"{label(m):<16}{pc:7.2f}{po:7.2f}{pm:7.2f}{tau[(m, k)]:7.2f}")
            records.append(dict(case=kind, frame_id=fid, fold=k, model=m, p_clean=pc, p_black=po, p_meanfill=pm, tau=tau[(m, k)],
                                label=int(meta.loc[(fid, k)].label), polyp_coverage=float(meta.loc[(fid, k)].polyp_coverage)))
        axes[i, 3].axis("off")
        axes[i, 3].text(0, 0.95, "\n".join(txt), family="DejaVu Sans Mono", fontsize=5.6, va="top", transform=axes[i, 3].transAxes)
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figS_r1_16_failure_cases.{ext}")
    plt.close(fig)
    pd.DataFrame(records).to_csv(out / "r1_16_failure_cases.csv", index=False)
    return pd.DataFrame(records)


def load_p3_probs(models, r, k, fid):
    probs = {}
    for m in models:
        d = CV / REGIME / f"r{r}" / f"f{k}" / m / "phase3"
        out = pd.read_csv(next(d.rglob("*_test_outputs.csv")), usecols=["frame_id", "prob"])
        pack = pd.read_csv(PACKS / f"sun_cv5_r{r}_f{k}_perturb3" / "test.csv", usecols=["frame_id", "perturbation_id"])
        assert (out.frame_id.values == pack.frame_id.values).all()
        sel = (pack.frame_id == fid) & (pack.perturbation_id == "occfill_mean_a0p20")
        probs[m] = float(out.prob[sel.values].iloc[0])
    return probs


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain-root", type=Path, default=Path("/data/ssl4polyps/checkpoints_v3/pretrain"))
    ap.add_argument("--only", default="all", help="comma list of: tables,curves,confusion,loss,pretrain,gallery,failures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only != "all" else {"tables", "curves", "confusion", "loss", "pretrain", "gallery", "failures"}
    sun_root = Path(json.loads((ROOT / "data" / "roots.json").read_text())["sun"])
    models = list(ENCODERS)
    cache = args.out / "_frames_clean_occ20.pkl"
    if cache.exists():
        frames = pd.read_pickle(cache)
    else:
        frames = load_frames(models)
        frames.to_pickle(cache)
    md = []
    if "tables" in only:
        lines, lr_lines, reuse, _ = tables_r110(models, frames, args.out)
        (args.out / "table_r1_10.md").write_text("\n".join(lines) + "\n\n" + "\n".join(lr_lines) + "\n\nRate reused from: "
                                                 + ", ".join(f"{label(a)} <- {label(b)}" for a, b in reuse.items()) + "\n")
    if "curves" in only:
        curves(frames, models, args.out)
    if "confusion" in only:
        lines, _ = confusion(frames, models, args.out)
        (args.out / "table_r1_12_confusion.md").write_text("\n".join(lines) + "\n")
    if "loss" in only:
        loss_curves(models, args.out)
    if "pretrain" in only:
        pretrain_curves(args.pretrain_root, args.out)
    if "gallery" in only:
        fid = perturbation_gallery(frames, sun_root, args.out)
        (args.out / "r1_16_gallery_frame.txt").write_text(fid + "\n")
    if "failures" in only:
        failure_cases(frames, sun_root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
