"""Publication-grade JPEG metric plotting from ``metrics.jsonl``."""

from __future__ import annotations

import json
import math
import os
import textwrap
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

# Prefer DejaVu Sans for arrows (↓/↑/→) with Windows Tahoma/Arial/Segoe UI fallback for Urdu/Arabic.
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Tahoma", "Arial", "Segoe UI"]
plt.rcParams["font.family"] = "sans-serif"

# Modern colorblind-safe palette
BLUE = "#2563EB"
RED = "#DC2626"
GREEN = "#059669"
VIOLET = "#7C3AED"
AMBER = "#D97706"
CYAN = "#0891B2"
SLATE = "#475569"
DARK = "#0F172A"
GRID = "#E2E8F0"
FIG_BG = "#F8FAFC"
AX_BG = "#FFFFFF"


def load_metrics_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Safely load valid JSON records from a ``metrics.jsonl`` file."""
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "step" in obj:
                records.append(obj)
    records.sort(key=lambda r: float(r.get("step", 0)))
    return records


def _extract_series(
    records: Sequence[dict[str, Any]],
    key: str,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[float] = []
    ys: list[float] = []
    for rec in records:
        val = rec.get(key)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            xs.append(float(rec["step"]))
            ys.append(fval * scale)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _ema(values: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    if len(values) <= 1:
        return values.copy()
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _style_ax(ax: plt.Axes, title: str, xlabel: str = "Step", ylabel: str = "") -> None:
    ax.set_facecolor(AX_BG)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=DARK, pad=10)
    ax.set_xlabel(xlabel, fontsize=9.5, color=SLATE)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color=SLATE)
    ax.tick_params(axis="both", labelsize=8.5, colors=SLATE)


def _placeholder(ax: plt.Axes, text: str = "Awaiting data...") -> None:
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10,
        color="#94A3B8",
        style="italic",
    )


def _plot_with_ema(
    ax: plt.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    label: str,
    color: str,
    marker: Optional[str] = None,
    linewidth: float = 2.0,
    show_raw: bool = True,
) -> bool:
    if len(xs) == 0:
        return False
    if len(xs) >= 5 and show_raw:
        ax.plot(xs, ys, color=color, alpha=0.28, linewidth=1.1, label=None)
        ax.plot(xs, _ema(ys, alpha=0.25), color=color, linewidth=linewidth, label=f"{label} (EMA)")
    else:
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=linewidth,
            marker=marker or ("o" if len(xs) <= 12 else None),
            markersize=4.5,
            label=label,
        )
    return True


def _save_jpg(fig: plt.Figure, out_path: Path, dpi: int = 180) -> Path:
    """Atomically write JPEG so live viewers never read a truncated file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jpg.tmp")
    fig.savefig(
        tmp_path,
        format="jpeg",
        dpi=dpi,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.22,
        pil_kwargs={"quality": 95, "optimize": True},
    )
    plt.close(fig)
    os.replace(tmp_path, out_path)
    return out_path


def _plot_loss_and_perplexity(
    records: Sequence[dict[str, Any]],
    plots_dir: Path,
    title_prefix: str,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), facecolor=FIG_BG)
    tok_x, tok_y = _extract_series(records, "tokens/seen_millions")
    subtitle_tok = f" (total {tok_y[-1]:.2f}M tokens)" if len(tok_y) > 0 else ""
    fig.suptitle(
        f"{title_prefix} — Loss, Perplexity & Learning Rate{subtitle_tok}",
        fontsize=14,
        fontweight="bold",
        color=DARK,
        y=1.01,
    )

    _style_ax(ax1, "Training & Validation Loss (↓)", ylabel="Loss (↓ lower is better)")
    has1 = False
    has1 |= _plot_with_ema(ax1, *_extract_series(records, "train/loss"), "Train Total (↓)", BLUE)
    has1 |= _plot_with_ema(ax1, *_extract_series(records, "train/ce_loss"), "Train CE (↓)", CYAN, linewidth=1.7)
    vx, vy = _extract_series(records, "val/loss")
    if len(vx) > 0:
        ax1.plot(vx, vy, color=RED, linewidth=2.2, marker="o", markersize=5.5, label="Val Loss (↓)")
        has1 = True
    if has1:
        ax1.legend(frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.5, loc="best")
    else:
        _placeholder(ax1)

    _style_ax(ax2, "Perplexity (↓) & Learning Rate Schedule", ylabel="Perplexity (↓ lower is better)")
    tp_x, tp_y = _extract_series(records, "train/ppl")
    vp_x, vp_y = _extract_series(records, "val/ppl")
    lr_x, lr_y = _extract_series(records, "train/lr")
    has2 = False
    all_ppl: list[float] = []
    if len(tp_x) > 0:
        has2 |= _plot_with_ema(ax2, tp_x, tp_y, "Train PPL (↓)", VIOLET)
        all_ppl.extend(tp_y.tolist())
    if len(vp_x) > 0:
        ax2.plot(vp_x, vp_y, color=RED, linewidth=2.2, marker="s", markersize=5.0, label="Val PPL (↓)")
        all_ppl.extend(vp_y.tolist())
        has2 = True
    if all_ppl and min(all_ppl) > 0 and (max(all_ppl) / min(all_ppl)) > 10.0:
        ax2.set_yscale("log")

    handles, labels = ax2.get_legend_handles_labels()
    if len(lr_x) > 0:
        ax2r = ax2.twinx()
        ax2r.spines["top"].set_visible(False)
        ax2r.spines["right"].set_color("#CBD5E1")
        ax2r.plot(lr_x, lr_y, color=AMBER, linestyle="--", linewidth=1.8, label="Learning Rate")
        ax2r.set_ylabel("Learning Rate", fontsize=9.5, color=AMBER)
        ax2r.tick_params(axis="y", labelsize=8.5, colors=AMBER)
        ax2r.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        hr, lr_lbl = ax2r.get_legend_handles_labels()
        handles.extend(hr)
        labels.extend(lr_lbl)
        has2 = True
    if has2:
        ax2.legend(handles, labels, frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.3, loc="best")
    else:
        _placeholder(ax2)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_jpg(fig, plots_dir / "01_loss_and_perplexity.jpg")


def _plot_quality_and_generation(
    records: Sequence[dict[str, Any]],
    plots_dir: Path,
    title_prefix: str,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), facecolor=FIG_BG)
    fig.suptitle(
        f"{title_prefix} — Token Accuracy & Generation Quality",
        fontsize=14,
        fontweight="bold",
        color=DARK,
        y=1.01,
    )

    _style_ax(ax1, "Teacher-Forced Token Accuracy (↑)", ylabel="Accuracy % (↑ higher is better)")
    has1 = False
    has1 |= _plot_with_ema(
        ax1, *_extract_series(records, "train/tok_acc", scale=100.0), "Train Tok Acc (↑)", BLUE
    )
    vax, vay = _extract_series(records, "val/tok_acc", scale=100.0)
    if len(vax) > 0:
        ax1.plot(vax, vay, color=GREEN, linewidth=2.3, marker="o", markersize=5.5, label="Val Tok Acc (↑)")
        has1 = True
    has1 |= _plot_with_ema(
        ax1,
        *_extract_series(records, "train/mlm_acc", scale=100.0),
        "Train MLM Acc (↑)",
        CYAN,
        linewidth=1.7,
        show_raw=False,
    )
    mvx, mvy = _extract_series(records, "val/mlm_acc", scale=100.0)
    if len(mvx) > 0:
        ax1.plot(mvx, mvy, color=VIOLET, linewidth=2.1, linestyle="--", marker="D", markersize=4.8, label="Val MLM Acc (↑)")
        has1 = True
    if has1:
        ax1.set_ylim(0, 102)
        ax1.legend(frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.2, loc="best")
    else:
        _placeholder(ax1)

    _style_ax(ax2, "Autoregressive Generation Metrics (↑)", ylabel="Score 0-100 (↑ higher is better)")
    has2 = False
    for key, label, color, marker in [
        ("val/bleu", "BLEU-4 (↑)", BLUE, "o"),
        ("val/rouge_l", "ROUGE-L (↑)", GREEN, "s"),
        ("val/exact_match", "Exact Match % (↑)", VIOLET, "^"),
    ]:
        scale = 100.0 if key == "val/exact_match" else 1.0
        gx, gy = _extract_series(records, key, scale=scale)
        if len(gx) > 0:
            ax2.plot(gx, gy, color=color, linewidth=2.2, marker=marker, markersize=5.5, label=label)
            has2 = True
    if has2:
        ax2.set_ylim(-1, max(10.0, ax2.get_ylim()[1] * 1.15))
        ax2.legend(frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.5, loc="best")
    else:
        _placeholder(ax2, "Awaiting eval generation...")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_jpg(fig, plots_dir / "02_quality_and_generation.jpg")


def _plot_loop_dynamics_and_novelties(
    records: Sequence[dict[str, Any]],
    plots_dir: Path,
    title_prefix: str,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), facecolor=FIG_BG)
    (ax_tl, ax_tr), (ax_bl, ax_br) = axes
    fig.suptitle(
        f"{title_prefix} — Recurrent Loop Dynamics & Novelty Telemetry",
        fontsize=14,
        fontweight="bold",
        color=DARK,
        y=1.005,
    )

    palette = [BLUE, CYAN, GREEN, VIOLET, AMBER, RED]

    # Top-left: Per-loop supervised loss + test-time depth scaling
    _style_ax(ax_tl, "Per-Loop CE & Test-Time Depth Scaling (↓)", ylabel="CE Loss (↓)")
    all_keys = sorted({k for r in records for k in r.keys()})
    sup_keys = [k for k in all_keys if k.startswith("loss_by_loop/sup_")]
    depth_keys = [
        k
        for k in all_keys
        if k.startswith("depth_scaling/")
        and k.endswith("_loss")
        and "depth_gain" not in k
        and "overthinking" not in k
    ]
    has_tl = False
    for idx, k in enumerate(sup_keys):
        lbl = f"Sup Loop {k.split('_')[-1]}"
        has_tl |= _plot_with_ema(
            ax_tl, *_extract_series(records, k), lbl, palette[idx % len(palette)], linewidth=1.6, show_raw=False
        )
    for idx, k in enumerate(depth_keys):
        tag = k.split("/")[1].replace("_loss", "")
        dx, dy = _extract_series(records, k)
        if len(dx) > 0:
            ax_tl.plot(
                dx,
                dy,
                color=palette[(idx + 2) % len(palette)],
                linestyle="--",
                linewidth=2.0,
                marker="D",
                markersize=4.5,
                label=f"Eval {tag}",
            )
            has_tl = True
    if has_tl:
        ax_tl.legend(frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.0, ncol=2, loc="best")
    else:
        _placeholder(ax_tl)

    # Top-right: Ouro Adaptive Exit Gate
    _style_ax(ax_tr, "Ouro Adaptive Exit Gate", ylabel="Expected Depth (loops)")
    ed_x, ed_y = _extract_series(records, "exit_gate/expected_depth")
    en_x, en_y = _extract_series(records, "exit_gate/entropy")
    handles, labels = [], []
    has_tr = False
    if len(ed_x) > 0:
        has_tr |= _plot_with_ema(ax_tr, ed_x, ed_y, "Expected Depth", BLUE, show_raw=False)
        h1, l1 = ax_tr.get_legend_handles_labels()
        handles.extend(h1)
        labels.extend(l1)
    if len(en_x) > 0:
        ax_tr_r = ax_tr.twinx()
        ax_tr_r.spines["top"].set_visible(False)
        ax_tr_r.spines["right"].set_color("#CBD5E1")
        ax_tr_r.plot(en_x, en_y, color=AMBER, linestyle="--", linewidth=1.9, label="Exit Entropy (nats)")
        ax_tr_r.set_ylabel("Entropy (nats)", fontsize=9.5, color=AMBER)
        ax_tr_r.tick_params(axis="y", labelsize=8.5, colors=AMBER)
        h2, l2 = ax_tr_r.get_legend_handles_labels()
        handles.extend(h2)
        labels.extend(l2)
        has_tr = True
    if has_tr:
        ax_tr.legend(handles, labels, frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.3, loc="best")
    else:
        _placeholder(ax_tr)

    # Bottom-left: Latent stability & Contraction Loss
    _style_ax(ax_bl, "Latent Stability (↓), InfiLoop Gamma & Contraction (↓)", ylabel="Rel. Delta (↓) / Gamma")
    h_bl, l_bl = [], []
    has_bl = False
    for key, lbl, color in [
        ("loop_delta/enc_last", "Enc Rel Delta", BLUE),
        ("loop_delta/dec_last", "Dec Rel Delta", VIOLET),
        ("infiloop/enc_mean_gamma", "Enc InfiLoop gamma", CYAN),
        ("infiloop/dec_mean_gamma", "Dec InfiLoop gamma", GREEN),
    ]:
        has_bl |= _plot_with_ema(ax_bl, *_extract_series(records, key), lbl, color, linewidth=1.7, show_raw=False)
    if has_bl:
        hb, lb = ax_bl.get_legend_handles_labels()
        h_bl.extend(hb)
        l_bl.extend(lb)
    cx, cy = _extract_series(records, "novelty/contraction_loss")
    if len(cx) > 0:
        ax_bl_r = ax_bl.twinx()
        ax_bl_r.spines["top"].set_visible(False)
        ax_bl_r.spines["right"].set_color("#CBD5E1")
        ax_bl_r.plot(cx, cy, color=RED, linestyle=":", linewidth=2.0, label="Contraction Loss (↓)")
        ax_bl_r.set_ylabel("Contraction Loss (↓)", fontsize=9.5, color=RED)
        ax_bl_r.tick_params(axis="y", labelsize=8.5, colors=RED)
        hr, lr = ax_bl_r.get_legend_handles_labels()
        h_bl.extend(hr)
        l_bl.extend(lr)
        has_bl = True
    if has_bl:
        ax_bl.legend(h_bl, l_bl, frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.0, loc="best")
    else:
        _placeholder(ax_bl)

    # Bottom-right: Cross-Depth Memory Router Weights
    _style_ax(ax_br, "Cross-Depth Memory Router Weights", ylabel="Softmax Weight")
    has_br = False
    for key, lbl, color in [
        ("novelty/cross_router_w_surface", "Surface (Post-Prelude)", CYAN),
        ("novelty/cross_router_w_mid", "Mid (t = T/2)", AMBER),
        ("novelty/cross_router_w_deep", "Deep (Post-Coda)", VIOLET),
    ]:
        wx, wy = _extract_series(records, key)
        if len(wx) > 0:
            ax_br.plot(wx, wy, color=color, linewidth=2.2, label=lbl)
            has_br = True
    if has_br:
        ax_br.set_ylim(-0.02, 1.05)
        ax_br.legend(frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.5, loc="best")
    else:
        _placeholder(ax_br, "Cross-depth router disabled")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_jpg(fig, plots_dir / "03_loop_dynamics_and_novelties.jpg")


def _plot_fp16_health_and_system(
    records: Sequence[dict[str, Any]],
    plots_dir: Path,
    title_prefix: str,
    total_vram_gb: float = 16.0,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), facecolor=FIG_BG)
    (ax_tl, ax_tr), (ax_bl, ax_br) = axes
    fig.suptitle(
        f"{title_prefix} — FP16 Numerical Health & System Performance",
        fontsize=14,
        fontweight="bold",
        color=DARK,
        y=1.005,
    )

    # Top-left: GradScaler scale & overflows
    _style_ax(ax_tl, "FP16 GradScaler & Overflow Events (↓)", ylabel="GradScaler Scale (log2)")
    sx, sy = _extract_series(records, "fp16/grad_scale")
    ox, oy = _extract_series(records, "fp16/overflow_steps_total")
    nx, ny = _extract_series(records, "fp16/nan_loss_events")
    h_tl, l_tl = [], []
    has_tl = False
    if len(sx) > 0:
        ax_tl.plot(sx, sy, color=BLUE, linewidth=2.1, label="GradScaler Scale")
        if np.all(sy > 0):
            ax_tl.set_yscale("log", base=2)
        h1, l1 = ax_tl.get_legend_handles_labels()
        h_tl.extend(h1)
        l_tl.extend(l1)
        has_tl = True
    if len(ox) > 0 or len(nx) > 0:
        ax_tl_r = ax_tl.twinx()
        ax_tl_r.spines["top"].set_visible(False)
        ax_tl_r.spines["right"].set_color("#CBD5E1")
        if len(ox) > 0:
            ax_tl_r.plot(ox, oy, color=RED, linestyle="--", linewidth=1.9, label="Overflows cumul. (↓)")
        if len(nx) > 0:
            ax_tl_r.plot(nx, ny, color=AMBER, linestyle=":", linewidth=1.9, label="NaN Losses cumul. (↓)")
        ax_tl_r.set_ylabel("Event Count (↓ 0 ideal)", fontsize=9.5, color=RED)
        ax_tl_r.tick_params(axis="y", labelsize=8.5, colors=RED)
        ax_tl_r.set_ylim(-0.2, max(2.0, float(np.max(oy) if len(oy) else 0.0) + 1.0))
        h2, l2 = ax_tl_r.get_legend_handles_labels()
        h_tl.extend(h2)
        l_tl.extend(l2)
        has_tl = True
    if has_tl:
        ax_tl.legend(h_tl, l_tl, frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.2, loc="best")
    else:
        _placeholder(ax_tl)

    # Top-right: Grad norms & max activation magnitude
    _style_ax(ax_tr, "Gradient Norms & Peak Activation", ylabel="L2 Grad Norm")
    h_tr, l_tr = [], []
    has_tr = False
    has_tr |= _plot_with_ema(
        ax_tr, *_extract_series(records, "fp16/grad_norm_pre_clip"), "Pre-Clip Norm", VIOLET, show_raw=False
    )
    has_tr |= _plot_with_ema(
        ax_tr, *_extract_series(records, "fp16/grad_norm_post_clip"), "Post-Clip Norm", GREEN, show_raw=False
    )
    if has_tr:
        h1, l1 = ax_tr.get_legend_handles_labels()
        h_tr.extend(h1)
        l_tr.extend(l1)
    mx, my = _extract_series(records, "fp16/max_activation_abs")
    if len(mx) > 0:
        ax_tr_r = ax_tr.twinx()
        ax_tr_r.spines["top"].set_visible(False)
        ax_tr_r.spines["right"].set_color("#CBD5E1")
        ax_tr_r.plot(mx, my, color=AMBER, linestyle="--", linewidth=1.8, label="Max |Activation|")
        ax_tr_r.set_ylabel("Max |Activation| (FP16 max=65504)", fontsize=8.8, color=AMBER)
        ax_tr_r.tick_params(axis="y", labelsize=8.5, colors=AMBER)
        h2, l2 = ax_tr_r.get_legend_handles_labels()
        h_tr.extend(h2)
        l_tr.extend(l2)
        has_tr = True
    if has_tr:
        ax_tr.legend(h_tr, l_tr, frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.2, loc="best")
    else:
        _placeholder(ax_tr)

    # Bottom-left: GPU VRAM
    _style_ax(ax_bl, "GPU VRAM Utilization (↓ vs limit)", ylabel="Memory GiB (↓)")
    has_bl = False
    for key, lbl, color, ls in [
        ("gpu/mem_allocated_gb", "Allocated (↓)", BLUE, "-"),
        ("gpu/mem_reserved_gb", "Reserved (↓)", CYAN, "--"),
        ("gpu/mem_peak_gb", "Peak Allocated (↓)", RED, "-"),
    ]:
        gx, gy = _extract_series(records, key)
        if len(gx) > 0:
            ax_bl.plot(gx, gy, color=color, linestyle=ls, linewidth=2.0, label=lbl)
            has_bl = True
    if has_bl:
        ax_bl.axhline(total_vram_gb, color=DARK, linestyle=":", linewidth=1.4, label=f"GPU Limit ({total_vram_gb:.1f} GiB)")
        peak_vals = []
        for key in ("gpu/mem_allocated_gb", "gpu/mem_reserved_gb", "gpu/mem_peak_gb"):
            _, gy = _extract_series(records, key)
            if len(gy) > 0:
                peak_vals.append(float(np.max(gy)))
        y_top = max(total_vram_gb * 1.12, (max(peak_vals) * 1.08) if peak_vals else total_vram_gb * 1.12)
        ax_bl.set_ylim(0, y_top)
        ax_bl.legend(frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.3, loc="best")
    else:
        _placeholder(ax_bl, "CPU run (no CUDA VRAM)")

    # Bottom-right: Throughput & cumulative tokens (or step latency)
    _style_ax(ax_br, "Throughput (↑) & Cumulative Tokens Seen (↑)", ylabel="Tokens / sec (↑)")
    tx, ty = _extract_series(records, "perf/tokens_per_sec")
    tmx, tmy = _extract_series(records, "tokens/seen_millions")
    lx, ly = _extract_series(records, "perf/step_ms")
    h_br, l_br = [], []
    has_br = False
    if len(tx) > 0:
        has_br |= _plot_with_ema(ax_br, tx, ty, "Throughput tok/s (↑)", GREEN, show_raw=False)
        h1, l1 = ax_br.get_legend_handles_labels()
        h_br.extend(h1)
        l_br.extend(l1)
    if len(tmx) > 0:
        ax_br_r = ax_br.twinx()
        ax_br_r.spines["top"].set_visible(False)
        ax_br_r.spines["right"].set_color("#CBD5E1")
        ax_br_r.plot(tmx, tmy, color=BLUE, linestyle="--", linewidth=2.0, label="Tokens Seen M (↑)")
        ax_br_r.set_ylabel("Cumulative Tokens M (↑)", fontsize=9.5, color=BLUE)
        ax_br_r.tick_params(axis="y", labelsize=8.5, colors=BLUE)
        h2, l2 = ax_br_r.get_legend_handles_labels()
        h_br.extend(h2)
        l_br.extend(l2)
        has_br = True
    elif len(lx) > 0:
        ax_br_r = ax_br.twinx()
        ax_br_r.spines["top"].set_visible(False)
        ax_br_r.spines["right"].set_color("#CBD5E1")
        ax_br_r.plot(lx, ly, color=SLATE, linestyle="--", linewidth=1.8, label="Step Time ms (↓)")
        ax_br_r.set_ylabel("Step Time ms (↓)", fontsize=9.5, color=SLATE)
        ax_br_r.tick_params(axis="y", labelsize=8.5, colors=SLATE)
        h2, l2 = ax_br_r.get_legend_handles_labels()
        h_br.extend(h2)
        l_br.extend(l2)
        has_br = True
    if has_br:
        ax_br.legend(h_br, l_br, frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.3, loc="best")
    else:
        _placeholder(ax_br)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_jpg(fig, plots_dir / "04_fp16_health_and_system.jpg")


def plot_depth_sweep(
    sweep_data: dict[str, Any],
    plots_dir: str | Path,
    title_prefix: str = "LoopedSeq2Seq",
) -> Path:
    """Render 2x2 publication-grade loop-depth sweep JPEG (``05_loop_depth_sweep.jpg``)."""
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sym = list(sweep_data.get("symmetric", []))
    asym = list(sweep_data.get("asymmetric", []))
    t_min = int(sweep_data.get("train_loops_min", 2))
    t_max = int(sweep_data.get("train_loops_max", 6))
    ckpt_step = int(sweep_data.get("checkpoint_step", 0))

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), facecolor=FIG_BG)
    (ax_tl, ax_tr), (ax_bl, ax_br) = axes
    fig.suptitle(
        f"{title_prefix} — Loop-Depth Scaling & Asymmetric Enc/Dec Sweep (step {ckpt_step})",
        fontsize=14,
        fontweight="bold",
        color=DARK,
        y=1.005,
    )

    if sym:
        ts = np.array([r["enc_loops"] for r in sym], dtype=np.float64)
        losses = np.array([r["loss"] for r in sym], dtype=np.float64)
        accs = np.array([r["tok_acc"] * 100.0 for r in sym], dtype=np.float64)
        lats = np.array([r["latency_ms"] for r in sym], dtype=np.float64)
        enc_d = np.array([r.get("enc_rel_delta", 0.0) for r in sym], dtype=np.float64)
        dec_d = np.array([r.get("dec_rel_delta", 0.0) for r in sym], dtype=np.float64)

        # Top-Left: Val Loss vs Loop Depth T with training band
        _style_ax(ax_tl, "Validation Loss vs. Loop Depth T (↓)", xlabel="Loop Depth T (Enc = Dec)", ylabel="Validation Loss (↓)")
        ax_tl.axvspan(t_min, t_max, color=GREEN, alpha=0.12, label=f"Train Range [{t_min}, {t_max}]")
        ax_tl.axvline(t_max, color=GREEN, linestyle=":", linewidth=1.3, alpha=0.8)
        ax_tl.plot(ts, losses, color=BLUE, linewidth=2.3, marker="o", markersize=6.0, label="Val Loss (↓)")
        best_idx = int(np.argmin(losses))
        ax_tl.scatter(
            [ts[best_idx]],
            [losses[best_idx]],
            color=AMBER,
            marker="*",
            s=220,
            zorder=5,
            label=f"Best T={int(ts[best_idx])} ({losses[best_idx]:.3f})",
        )
        ax_tl.set_xticks(ts)
        ax_tl.legend(frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.3, loc="best")

        # Top-Right: Quality vs Latency Pareto
        _style_ax(ax_tr, "Token Accuracy (↑) vs. Compute Latency (↓)", xlabel="Batch Latency ms (↓)", ylabel="Token Accuracy % (↑)")
        ax_tr.plot(lats, accs, color=VIOLET, linewidth=2.0, linestyle="--", alpha=0.75)
        ax_tr.scatter(lats, accs, color=VIOLET, s=65, zorder=4)
        for t_val, x_l, y_a in zip(ts, lats, accs):
            ax_tr.annotate(
                f"T={int(t_val)}",
                (x_l, y_a),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=8.2,
                color=DARK,
            )

        # Bottom-Left: Latent State Convergence
        _style_ax(
            ax_bl,
            "Latent Convergence — Final Rel. Delta (↓)",
            xlabel="Loop Depth T",
            ylabel="||Delta_T|| / ||s_{T-1}|| (↓)",
        )
        ax_bl.axvspan(t_min, t_max, color=GREEN, alpha=0.10)
        ax_bl.plot(ts, enc_d, color=BLUE, linewidth=2.1, marker="o", markersize=5.0, label="Encoder Last Delta")
        ax_bl.plot(ts, dec_d, color=CYAN, linewidth=2.1, marker="s", markersize=5.0, label="Decoder Last Delta")
        ax_bl.set_xticks(ts)
        ax_bl.legend(frameon=True, facecolor=AX_BG, edgecolor=GRID, fontsize=8.5, loc="best")
    else:
        for ax in (ax_tl, ax_tr, ax_bl):
            _placeholder(ax, "No symmetric sweep data")

    # Bottom-Right: Asymmetric Enc vs Dec comparison
    _style_ax(
        ax_br,
        "Symmetric vs. Asymmetric (Enc, Dec) Loops (↓)",
        xlabel="(Enc Loops, Dec Loops)",
        ylabel="Validation Loss (↓)",
    )
    selected_sym = [r for r in sym if r["enc_loops"] in (2, 6, 12)]
    combined = selected_sym + asym
    if combined:
        labels_b = [f"({r['enc_loops']},{r['dec_loops']})" for r in combined]
        vals_b = [r["loss"] for r in combined]
        colors_b = [BLUE if r["enc_loops"] == r["dec_loops"] else AMBER for r in combined]
        x_pos = np.arange(len(labels_b))
        bars = ax_br.bar(x_pos, vals_b, color=colors_b, width=0.62, edgecolor="#CBD5E1", linewidth=0.7)
        ax_br.set_xticks(x_pos)
        ax_br.set_xticklabels(labels_b, fontsize=8.5)
        y_min = min(vals_b)
        y_max = max(vals_b)
        pad = max(0.05, (y_max - y_min) * 0.35)
        ax_br.set_ylim(max(0.0, y_min - pad), y_max + pad)
        for bar, v in zip(bars, vals_b):
            ax_br.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + pad * 0.08,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=DARK,
            )
    else:
        _placeholder(ax_br, "No asymmetric sweep data")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_jpg(fig, out_dir / "05_loop_depth_sweep.jpg")


def _load_tail_jsonl(path: Path, limit: int) -> list[dict[str, Any]]:
    if not path.exists() or limit <= 0:
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows[-limit:]


def _contains_rtl(text: str) -> bool:
    return any(
        (0x0600 <= ord(ch) <= 0x06FF)
        or (0x0750 <= ord(ch) <= 0x077F)
        or (0xFB50 <= ord(ch) <= 0xFEFC)
        for ch in text
    )


def _shape_text_for_matplotlib(text: str) -> tuple[str, Optional[str]]:
    """Reshape & bidi-reorder Arabic/Urdu lines so Matplotlib renders joined RTL glyphs."""
    if not _contains_rtl(text):
        return text, None
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
    except ImportError:
        return text, "Tahoma"
    shaped_lines = [get_display(arabic_reshaper.reshape(line)) for line in text.split("\n")]
    return "\n".join(shaped_lines), "Tahoma"


def _truncate_wrap(
    text: str,
    max_chars: int = 180,
    width: int = 108,
    max_lines: int = 2,
    keep_tail: bool = False,
) -> str:
    clean = " ".join(str(text).split())
    if not clean:
        return "(empty)"
    if len(clean) > max_chars:
        if keep_tail:
            clean = "..." + clean[-(max_chars - 3) :].lstrip()
        else:
            clean = clean[: max_chars - 3].rstrip() + "..."
    wrapped = textwrap.wrap(clean, width=width)
    if len(wrapped) > max_lines:
        wrapped = wrapped[-max_lines:] if keep_tail else wrapped[:max_lines]
        if keep_tail and not wrapped[0].startswith("..."):
            wrapped[0] = "..." + wrapped[0][3:].lstrip()
        elif not keep_tail and not wrapped[-1].endswith("..."):
            wrapped[-1] = wrapped[-1][: max(1, width - 3)].rstrip() + "..."
    return "\n".join(wrapped)


_TASK_BADGES: tuple[tuple[str, str, str], ...] = (
    ("translate English to Urdu:", "EN→UR", "#059669"),
    ("translate English to Arabic:", "EN→AR", "#0D9488"),
    ("translate Arabic to English:", "AR→EN", "#0891B2"),
    ("translate German to English:", "DE→EN", "#2563EB"),
    ("translate French to English:", "FR→EN", "#0284C7"),
    ("translate English to Spanish:", "EN→ES", "#0EA5E9"),
    ("complete text:", "COMPLETE", "#7C3AED"),
    ("summarize dialogue:", "SUMMARIZE", "#D97706"),
    ("summarize news:", "NEWS SUM", "#EA580C"),
    ("instruct:", "INSTRUCT", "#4F46E5"),
    ("answer question:", "QA", "#9333EA"),
    ("fill masks:", "MLM", "#DC2626"),
)


def _split_task_badge(raw_src: str) -> tuple[str, str, str]:
    stripped = str(raw_src).strip()
    lower = stripped.lower()
    for prefix, label, color in _TASK_BADGES:
        if lower.startswith(prefix.lower()):
            body = stripped[len(prefix) :].strip()
            return label, color, body
    return "SEQ2SEQ", SLATE, stripped


def _draw_sample_card(
    ax: plt.Axes,
    x: float,
    y_top: float,
    w: float,
    h: float,
    item: dict[str, Any],
    show_ref: bool,
    accent: str,
    fill: str,
) -> None:
    task_label, task_color, src_body = _split_task_badge(str(item.get("src", "")))
    card_accent = task_color if task_label != "SEQ2SEQ" else accent
    card = FancyBboxPatch(
        (x, y_top - h),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.010",
        facecolor=fill,
        edgecolor="#CBD5E1",
        linewidth=1.0,
    )
    ax.add_patch(card)
    stripe = FancyBboxPatch(
        (x, y_top - h),
        0.007,
        h,
        boxstyle="square,pad=0.0",
        facecolor=card_accent,
        edgecolor="none",
    )
    ax.add_patch(stripe)

    # Colored task badge on top-left
    badge_w = 0.072 if len(task_label) <= 6 else 0.094
    badge = FancyBboxPatch(
        (x + 0.018, y_top - 0.021),
        badge_w,
        0.017,
        boxstyle="round,pad=0.002,rounding_size=0.005",
        facecolor=card_accent,
        edgecolor="none",
    )
    ax.add_patch(badge)
    ax.text(
        x + 0.018 + badge_w / 2.0,
        y_top - 0.0125,
        task_label,
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color="#FFFFFF",
    )

    meta_parts: list[str] = []
    if "step" in item:
        meta_parts.append(f"step {item['step']}")
    if "enc_loops" in item and "dec_loops" in item:
        meta_parts.append(f"T=({item['enc_loops']},{item['dec_loops']})")
    if "exact_match" in item:
        meta_parts.append(f"EM={int(bool(item['exact_match']))} (↑)")
    if "latency_ms" in item:
        meta_parts.append(f"{float(item['latency_ms']):.1f} ms (↓)")
    meta_txt = "  |  ".join(meta_parts)

    ax.text(
        x + w - 0.015,
        y_top - 0.0125,
        meta_txt,
        ha="right",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=card_accent,
    )

    cur_y = y_top - 0.027
    line_step = 0.0185
    src_keep_tail = task_label == "COMPLETE"
    src_wrapped = _truncate_wrap(src_body, max_chars=170, width=102, max_lines=1, keep_tail=src_keep_tail)
    src_disp, src_font = _shape_text_for_matplotlib(src_wrapped)
    src_kw: dict[str, Any] = {"fontname": src_font} if src_font else {}
    ax.text(x + 0.018, cur_y, "INPUT:", ha="left", va="top", fontsize=7.6, fontweight="bold", color=DARK)
    ax.text(x + 0.088, cur_y, src_disp, ha="left", va="top", fontsize=7.7, color=SLATE, **src_kw)
    cur_y -= line_step

    if show_ref and item.get("ref") is not None:
        ref_wrapped = _truncate_wrap(item.get("ref", ""), max_chars=125, width=102, max_lines=1)
        ref_disp, ref_font = _shape_text_for_matplotlib(ref_wrapped)
        ref_kw: dict[str, Any] = {"fontname": ref_font} if ref_font else {}
        ax.text(x + 0.018, cur_y, "TARGET:", ha="left", va="top", fontsize=7.6, fontweight="bold", color=GREEN)
        ax.text(x + 0.088, cur_y, ref_disp, ha="left", va="top", fontsize=7.7, color=DARK, **ref_kw)
        cur_y -= line_step

    pred_raw = item.get("pred", "")
    pred_wrapped = _truncate_wrap(pred_raw, max_chars=125, width=102, max_lines=1)
    pred_disp, pred_font = _shape_text_for_matplotlib(pred_wrapped)
    pred_kw: dict[str, Any] = {"fontname": pred_font} if pred_font else {}
    pred_color = BLUE if pred_raw.strip() else "#94A3B8"
    ax.text(x + 0.018, cur_y, "OUTPUT:", ha="left", va="top", fontsize=7.6, fontweight="bold", color=card_accent)
    ax.text(x + 0.088, cur_y, pred_disp, ha="left", va="top", fontsize=7.7, color=pred_color, fontweight="medium", **pred_kw)


def plot_sample_showcase(
    run_dir: str | Path,
    plots_dir: str | Path,
    title_prefix: str = "LoopedSeq2Seq",
    max_eval_samples: int = 6,
    max_inf_samples: int = 4,
) -> Path:
    """Render a JPEG showcase page of inferred INPUT / TARGET / OUTPUT text cards."""
    r_dir = Path(run_dir)
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_rows = _load_tail_jsonl(r_dir / "samples_eval.jsonl", max_eval_samples)
    inf_rows = _load_tail_jsonl(r_dir / "samples_inference.jsonl", max_inf_samples)
    bottom_label = "Standalone Inference Generations (INPUT → OUTPUT)"
    bottom_accent = VIOLET
    bottom_fill = "#F5F3FF"
    show_bottom_ref = False
    if not inf_rows:
        inf_rows = _load_tail_jsonl(r_dir / "samples_train.jsonl", max_inf_samples)
        bottom_label = "Latest Teacher-Forced Training Samples (INPUT → TARGET / OUTPUT)"
        bottom_accent = CYAN
        bottom_fill = "#ECFEFF"
        show_bottom_ref = True

    fig = plt.figure(figsize=(14.6, 13.4), facecolor=FIG_BG)
    ax = fig.add_axes([0.02, 0.015, 0.96, 0.935])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    fig.suptitle(
        f"{title_prefix} — Inferred Input / Output Text Samples (6 Pure-NLP Tasks)",
        fontsize=14.5,
        fontweight="bold",
        color=DARK,
        y=0.978,
    )

    if not eval_rows and not inf_rows:
        ax.text(
            0.5,
            0.5,
            "Awaiting logged sample texts (samples_eval.jsonl / samples_inference.jsonl)...",
            ha="center",
            va="center",
            fontsize=12,
            color="#94A3B8",
            style="italic",
        )
        return _save_jpg(fig, out_dir / "06_inference_samples.jpg")

    # Top section: Validation autoregressive generations (up to 6 task cards)
    ax.text(
        0.02,
        0.985,
        "Autoregressive Validation Samples (INPUT → TARGET / OUTPUT)",
        ha="left",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        color=BLUE,
    )
    if eval_rows:
        n_eval = len(eval_rows)
        card_h = min(0.084, 0.50 / max(n_eval, 1))
        gap = 0.016
        y_cursor = 0.952
        for item in eval_rows:
            _draw_sample_card(
                ax,
                x=0.02,
                y_top=y_cursor,
                w=0.96,
                h=card_h,
                item=item,
                show_ref=True,
                accent=BLUE,
                fill="#FFFFFF",
            )
            y_cursor -= card_h + gap
    else:
        ax.text(0.5, 0.72, "Awaiting first evaluation generation...", ha="center", va="center", fontsize=10, color="#94A3B8", style="italic")

    # Bottom section: Standalone inference (or latest train fallback)
    bottom_header_y = 0.348 if show_bottom_ref else 0.330
    ax.text(
        0.02,
        bottom_header_y,
        bottom_label,
        ha="left",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        color=bottom_accent,
    )
    if inf_rows:
        card_h = 0.072 if show_bottom_ref else 0.064
        gap = 0.010 if show_bottom_ref else 0.013
        y_cursor = bottom_header_y - 0.026
        for item in inf_rows:
            _draw_sample_card(
                ax,
                x=0.02,
                y_top=y_cursor,
                w=0.96,
                h=card_h,
                item=item,
                show_ref=show_bottom_ref,
                accent=bottom_accent,
                fill=bottom_fill,
            )
            y_cursor -= card_h + gap
    else:
        ax.text(0.5, 0.18, "Awaiting inference samples...", ha="center", va="center", fontsize=10, color="#94A3B8", style="italic")

    return _save_jpg(fig, out_dir / "06_inference_samples.jpg")


def plot_metrics_from_jsonl(
    jsonl_path: str | Path,
    plots_dir: str | Path,
    title_prefix: str = "LoopedSeq2Seq",
    total_vram_gb: float = 16.0,
) -> list[Path]:
    """Generate diagnostic JPEG plots (metrics + sample showcase) from ``metrics.jsonl``."""
    jp = Path(jsonl_path)
    records = load_metrics_jsonl(jp)
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _plot_loss_and_perplexity(records, out_dir, title_prefix),
        _plot_quality_and_generation(records, out_dir, title_prefix),
        _plot_loop_dynamics_and_novelties(records, out_dir, title_prefix),
        _plot_fp16_health_and_system(records, out_dir, title_prefix, total_vram_gb=total_vram_gb),
        plot_sample_showcase(jp.parent, out_dir, title_prefix=title_prefix),
    ]
