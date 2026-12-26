#!/usr/bin/env python3
"""Render Shardio Labs branded Hy4.1-Flash decode-curves X cards (dark & light); no inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "shardiolabs-bench"))
import shardiolabs_bench as cb

CTX_LABELS = ("0.5k", "2k", "8k", "16k", "30k", "60k", "110k")
CTX_INDEX = {lbl: i for i, lbl in enumerate(CTX_LABELS)}


def load_decode_curve(relpath: str) -> tuple[list[int], list[float]]:
    data = json.loads((ROOT / relpath).read_text())
    xs: list[int] = []
    ys: list[float] = []
    for pt in data["context_sweep"]["points"]:
        lbl = pt["label"]
        if lbl in CTX_INDEX:
            xs.append(CTX_INDEX[lbl])
            ys.append(float(pt["summary"]["decode_tps"]["median"]))
    return xs, ys


def _colors(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "amber": "#ffb224",
            "mint": "#3fd08f",
            "cyan": "#3fd0e4",
            "coral": "#ff6c71",
            "blue": "#6ea8ff",
            "lavender": "#b690ff",
        }
    return {
        "amber": "#d98200",
        "mint": "#0c7a52",
        "cyan": "#0885a3",
        "coral": "#c81e5a",
        "blue": "#0274bd",
        "lavender": "#6d28d9",
    }


def render_decode_curves(plt, image, path: Path, dark: bool = False) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    theme = "dark" if dark else "light"
    T = cb.mpl_theme(plt, theme)
    C = _colors(dark)

    bg = T["bg"]
    surface = T["surface"]
    fg = T["text"]
    muted = T["muted"]
    rule = T["rule"]
    accent_text = T["accent_text"]

    # 2400x1350 (16:9) — matches summary-wide-dark.png aspect & crispness
    fig = plt.figure(figsize=(15.0, 8.4375), dpi=160, facecolor=bg)
    width, height = fig.get_size_inches() * fig.dpi

    # Brand header logo (top-left, aligned with title margin)
    logo = image.open(T["logo"])
    logo_h = 46
    ax_logo = fig.add_axes((
        0.042,
        1.0 - 94 / height,
        logo_h * logo.width / logo.height / width,
        logo_h / height,
    ))
    ax_logo.imshow(logo)
    ax_logo.axis("off")

    # Title & subtitle
    fig.text(
        0.042, 0.858,
        "Hy4.1-Flash (220B-A12B) — Decode Speed vs. Context",
        fontsize=25, weight="bold", color=fg,
    )
    fig.text(
        0.042, 0.812,
        "Single-stream generation across all 12 VRAM bands (0.5k to 110k prompt tokens) · measured through Keystone 0.6.0 · 2026-12-26",
        fontsize=12.2, color=muted,
    )

    # Subtle surface cards behind each plot panel (zorder=-1 so axes render above them)
    for card_x, card_w in ((0.042, 0.448), (0.510, 0.448)):
        patch = FancyBboxPatch(
            (card_x, 0.145), card_w, 0.630,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            transform=fig.transFigure,
            facecolor=surface, edgecolor=rule, linewidth=1.1, zorder=-1,
        )
        fig.patches.append(patch)

    # Axes inside each card (leaving right breathing room for direct end labels)
    ax_left = fig.add_axes((0.082, 0.205, 0.396, 0.480), zorder=2)
    ax_right = fig.add_axes((0.550, 0.205, 0.396, 0.480), zorder=2)

    # Panel titles (inside top of each card)
    fig.text(0.060, 0.735, "8 to 36 GiB · MoE-cache / CPU-MoE (llama.cpp)",
             fontsize=13.5, weight="bold", color=fg)
    fig.text(0.060, 0.707, "tok/s ↑  ·  separate y-axis (0–80 tok/s)",
             fontsize=10.2, color=muted)

    fig.text(0.528, 0.735, "48 GiB to 1× H200 · All-GPU llama.cpp & vLLM",
             fontsize=13.5, weight="bold", color=fg)
    fig.text(0.528, 0.707, "tok/s ↑  ·  All-GPU SSD Engram (48–96 GiB) & CPU Engram (H200)",
             fontsize=10.2, color=muted)

    # Series definitions: (relpath, label, color, native, marker, lw, label_y_target, label_x_target, ha)
    small_series = [
        ("llamacpp/hy4.1-flash-iq1s-36gib/bench/results.json",   "36 GiB IQ1_S*",   C["amber"],    False, "D", 2.2, 46.5, 6.26, "left"),
        ("llamacpp/hy4.1-flash-iq1s-32gib/bench/results.json",   "32 GiB IQ1_S*",   C["coral"],    False, "s", 2.1, 34.5, 6.26, "left"),
        ("llamacpp/hy4.1-flash-iq2xxs-24gib/bench/results.json", "24 GiB IQ2_XXS",  C["mint"],     True,  "o", 2.8, 16.5, 6.26, "left"),
        ("llamacpp/hy4.1-flash-iq2xxs-12gib/bench/results.json", "12 GiB IQ2_XXS*", C["blue"],     False, "s", 2.0, 26.8, 5.26, "left"),
        ("llamacpp/hy4.1-flash-iq2xxs-16gib/bench/results.json", "16 GiB IQ2_XXS",  C["cyan"],     True,  "^", 2.6,  8.0, 5.26, "left"),
        ("llamacpp/hy4.1-flash-iq1s-8gib/bench/results.json",    "8 GiB IQ1_S*",    C["lavender"], False, "D", 2.0,  6.2, 3.82, "right"),
    ]

    high_series = [
        ("vllm/hy4.1-flash-int4-1xh200/bench/results.json",      "1× H200 vLLM",    C["amber"],    True,  "o", 3.2, 146.1, 6.26, "left"),
        ("llamacpp/hy4.1-flash-iq4xs-96gib/bench/results.json",  "96 GiB IQ4_XS",   C["mint"],     True,  "D", 2.6,  72.0, 6.26, "left"),
        ("llamacpp/hy4.1-flash-iq2m-64gib/bench/results.json",   "64 GiB IQ2_M*",   C["cyan"],     False, "s", 2.0,  56.5, 6.26, "left"),
        ("llamacpp/hy4.1-flash-iq1s-48gib/bench/results.json",   "48 GiB IQ1_S",    C["coral"],    True,  "^", 2.6,  41.0, 6.26, "left"),
        ("llamacpp/hy4.1-flash-iq3s-80gib/bench/results.json",   "80 GiB IQ3_S",    C["blue"],     True,  "s", 2.4,  25.5, 6.26, "left"),
        ("llamacpp/hy4.1-flash-iq3s-gb10/bench/results.json",    "1× GB10 IQ3_S",   C["lavender"], True,  "o", 2.4,  10.4, 6.26, "left"),
    ]

    def plot_panel(ax, specs, ylim_top: float, yticks: list[int], xlim_right: float) -> None:
        ax.set_facecolor(surface)
        for rel, label, color, native, marker, lw, y_lbl, x_lbl, ha in specs:
            xs, ys = load_decode_curve(rel)
            ls = "-" if native else "--"
            mfc = color if native else surface
            mew = 1.6 if not native else 0.9
            mec = color if not native else surface
            ax.plot(
                xs, ys,
                color=color, linestyle=ls, linewidth=lw,
                marker=marker, markersize=6.2 if native else 5.6,
                markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew,
                zorder=4 if native else 3,
            )
            x_end, y_end = xs[-1], ys[-1]
            val_str = f"{y_end:.0f}" if y_end >= 100 else f"{y_end:.1f}"
            # Subtle leader line when label is vertically offset from endpoint
            if abs(y_lbl - y_end) > 2.2:
                x0 = x_end + 0.06 if ha == "left" else x_end - 0.04
                x1 = x_lbl - 0.04 if ha == "left" else x_lbl + 0.06
                ax.plot(
                    [x0, x1], [y_end, y_lbl],
                    color=color, linewidth=0.9, alpha=0.55, linestyle="-", zorder=2,
                )
            text = f"{val_str}  {label}" if ha == "left" else f"{label}  {val_str}"
            ax.text(
                x_lbl, y_lbl,
                text,
                color=color,
                fontsize=9.5 if native else 9.1,
                weight="bold" if native else "normal",
                va="center", ha=ha, zorder=5,
            )

        ax.set_xlim(-0.22, xlim_right)
        ax.set_ylim(0, ylim_top)
        ax.set_xticks(range(len(CTX_LABELS)), CTX_LABELS)
        ax.set_yticks(yticks)
        ax.set_xlabel("Prompt length (tokens)", color=muted, fontsize=10.5, labelpad=8)
        ax.tick_params(axis="both", colors=muted, labelsize=10.2, length=0)
        ax.grid(axis="y", color=rule, linewidth=0.9, alpha=0.85, zorder=0)
        ax.grid(axis="x", color=rule, linewidth=0.6, alpha=0.45, linestyle=":", zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    plot_panel(ax_left, small_series, ylim_top=84, yticks=[0, 20, 40, 60, 80], xlim_right=8.75)
    plot_panel(ax_right, high_series, ylim_top=222, yticks=[0, 50, 100, 150, 200], xlim_right=8.75)

    # Highlight H200 60k peak (202 tok/s) & 0.5k start (176 tok/s) cleanly
    ax_right.annotate(
        "202 peak (60k)",
        xy=(5, 201.7), xytext=(4.85, 212.5),
        ha="center", va="bottom",
        fontsize=9.3, weight="bold", color=C["amber"],
    )
    ax_right.annotate(
        "176",
        xy=(0, 176.2), xytext=(0.05, 185.5),
        ha="left", va="bottom",
        fontsize=9.2, weight="bold", color=C["amber"],
    )
    # Highlight 96 GiB & 48 GiB starts on right panel and 36 / 24 GiB starts on left panel
    ax_right.text(0.02, 81.5, "76.5", fontsize=8.8, weight="bold", color=C["mint"], ha="left", va="bottom")
    ax_right.text(0.02, 53.5, "48.4", fontsize=8.8, weight="bold", color=C["blue"], ha="left", va="bottom")
    ax_left.text(0.02, 74.8, "71.8", fontsize=8.8, color=C["amber"], ha="left", va="bottom")
    ax_left.text(0.02, 27.6, "24.8", fontsize=8.8, weight="bold", color=C["mint"], ha="left", va="bottom")

    # Compact style legend (Solid = Native GPU vs Dashed = Projected on RTX PRO 6000)
    legend_handles = [
        Line2D([0], [0], color=fg, lw=2.6, ls="-", marker="o", markersize=5.8,
               markerfacecolor=fg, markeredgecolor=surface, label="Solid: native target GPU"),
        Line2D([0], [0], color=muted, lw=2.0, ls="--", marker="s", markersize=5.4,
               markerfacecolor=surface, markeredgecolor=muted, markeredgewidth=1.5,
               label="Dashed*: projected VRAM tier on RTX PRO 6000 (host bandwidth)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower left", bbox_to_anchor=(0.036, 0.088),
        ncol=2, frameon=False, fontsize=10.3, labelcolor=muted, handlelength=2.4, columnspacing=1.8,
    )

    # Footer matching summary-wide-dark.png
    fig.text(
        0.042, 0.046,
        "prompts 0.5k–110k tokens, max_tokens 128, 3 runs per point, temperature 0, medians · 8 GiB caps at 32k ctx, 12 & 16 GiB cap at 64k ctx",
        fontsize=10.0, color=muted,
    )
    fig.text(
        0.958, 0.046,
        cb.RECIPES_URL,
        fontsize=11.5, weight="bold", color=accent_text, ha="right",
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=bg, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "bench" / "all-tiers" / "summary")
    args = ap.parse_args()
    plt = cb.load_matplotlib("Hy4.1-Flash branded decode curves PNGs")
    if plt is None:
        raise SystemExit("Matplotlib required; run with uv run --with matplotlib --with pillow.")
    from PIL import Image

    for dark in (False, True):
        out = args.out / ("decode-curves-wide-dark.png" if dark else "decode-curves-wide.png")
        render_decode_curves(plt, Image, out, dark=dark)
        print("wrote", out)


if __name__ == "__main__":
    main()
