#!/usr/bin/env python3
"""Render Shardio Labs branded Qwen3-Embedding-8B VRAM-tier charts (light Fog & dark Ink).

Reads live measured JSON outputs directly from the recipe bench/ directories and renders
2400x1350 (16:9) PNGs using Shardio Labs' brand palette and header logos.

Usage:
    uv run --with matplotlib --with pillow python3 make_charts.py
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ASSETS = REPO / "tools" / "shardiolabs-bench" / "assets"
CHARTS = HERE / "charts"

THEMES = {
    "light": {
        "bg": "#f2f4f7",
        "surface": "#ffffff",
        "surface2": "#f8fafc",
        "text": "#0b0e14",
        "muted": "#5b6476",
        "rule": "#dce1ea",
        "accent": "#e59b00",
        "accent_text": "#8a5a00",
        "llamacpp": "#0c6a48",
        "vllm": "#e59b00",
        "sglang": "#0284c7",
        "ref_line": "#94a3b8",
        "logo": ASSETS / "shardiolabs-header-light.webp",
    },
    "dark": {
        "bg": "#0b0e14",
        "surface": "#131821",
        "surface2": "#19202c",
        "text": "#f2f4f7",
        "muted": "#8a93a6",
        "rule": "#252c38",
        "accent": "#ffb224",
        "accent_text": "#ffb224",
        "llamacpp": "#3fd08f",
        "vllm": "#ffb224",
        "sglang": "#6ea8ff",
        "ref_line": "#475569",
        "logo": ASSETS / "shardiolabs-header-dark.webp",
    },
}


def load_data() -> dict:
    parity = json.loads((REPO / "vllm/qwen3-embedding-8b-bf16-24gib/bench/parity-vs-bf16.json").read_text())

    def peak_512_tps(bench: dict) -> float:
        vals = [r["agg_tokens_per_s"] for r in bench["concurrency"] if r["batch_size"] == 1]
        vals += [r["tokens_per_s"] for r in bench["latency_matrix"] if r["target_tokens"] == 512 and "tokens_per_s" in r]
        return max(vals)

    def load_entry(label: str, sub: str, engine_key: str, tier: str, bench_path: Path, parity_key: str, park_path: Path | None = None):
        b = json.loads(bench_path.read_text())
        p = json.loads(park_path.read_text()) if park_path and park_path.exists() else None
        return {
            "label": label,
            "sub": sub,
            "engine": engine_key,
            "tier": tier,
            "vram_idle": b["vram_idle_gib"],
            "vram_peak": b["vram_peak_gib"],
            "cos": parity[parity_key]["mean_cos"],
            "top1": b["retrieval"]["top1"],
            "margin": b["retrieval"]["mean_margin"],
            "peak_tps": peak_512_tps(b),
            "park": p,
        }

    entries = [
        load_entry(
            "vLLM 0.35 · AWQ-INT4",
            "4k ctx · eager · MRL",
            "vllm", "8 GiB",
            REPO / "vllm/qwen3-embedding-8b-awq-12gib/bench/results-8gib.json",
            "qwen3-emb-8b-vllm-awq-8gib",
            REPO / "vllm/qwen3-embedding-8b-awq-12gib/bench/park-8gib.json",
        ),
        load_entry(
            "llama.cpp · Q4_K_M",
            "1×8k · q8_0 KV · 5 s start",
            "llamacpp", "8 GiB",
            REPO / "llamacpp/qwen3-embedding-8b-q4km-8gib/bench/results.json",
            "qwen3-emb-8b-q4km-8gib",
        ),
        load_entry(
            "vLLM 0.35 · AWQ-INT4",
            "16k ctx · MRL · deep park",
            "vllm", "12 GiB",
            REPO / "vllm/qwen3-embedding-8b-awq-12gib/bench/results.json",
            "qwen3-emb-8b-vllm-awq-12gib",
            REPO / "vllm/qwen3-embedding-8b-awq-12gib/bench/park.json",
        ),
        load_entry(
            "llama.cpp · Q8_0",
            "2×8k · q8_0 KV · 13 s start",
            "llamacpp", "12 GiB",
            REPO / "llamacpp/qwen3-embedding-8b-q8_0-12gib/bench/results.json",
            "qwen3-emb-8b-q8-12gib",
        ),
        load_entry(
            "vLLM 0.35 · BF16",
            "32k ctx · MRL · deep park",
            "vllm", "24 GiB",
            REPO / "vllm/qwen3-embedding-8b-bf16-24gib/bench/results.json",
            "qwen3-emb-8b-vllm-bf16-24gib",
            REPO / "vllm/qwen3-embedding-8b-bf16-24gib/bench/park.json",
        ),
        load_entry(
            "SGLang 1.0.1 · BF16",
            "32k ctx · MRL · restart_only",
            "sglang", "24–32 GiB",
            REPO / "sglang/qwen3-embedding-8b-bf16-24gib/bench/results.json",
            "qwen3-emb-8b-sglang-bf16-24gib",
        ),
    ]
    return {"entries": entries}


def add_logo(fig, logo_path: Path, x: float = 0.036, y: float = 0.935, target_h_px: int = 34):
    im = Image.open(logo_path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    w, h = im.size
    zoom = target_h_px / float(h)
    oi = OffsetImage(im, zoom=zoom)
    ab = AnnotationBbox(oi, (x, y), xycoords="figure fraction", box_alignment=(0.0, 0.5), frameon=False)
    fig.add_artist(ab)


def add_card(fig, x: float, y: float, w: float, h: float, T: dict):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=T["surface"],
        edgecolor=T["rule"],
        linewidth=1.3,
        zorder=1,
    )
    fig.add_artist(patch)


def fmt_k(tps: float) -> str:
    return f"{tps / 1000:.1f}k tok/s"


def draw_hero(data: dict, theme_name: str, out_path: Path) -> None:
    T = THEMES[theme_name]
    entries = data["entries"]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=T["bg"])

    # Header: logo + pill badge
    add_logo(fig, T["logo"], x=0.036, y=0.935, target_h_px=34)
    fig.text(
        0.964, 0.935, "KEYSTONE 0.6.0 · api: embeddings · 1× RTX 3090 24 GB",
        ha="right", va="center", fontsize=11, fontweight="bold",
        color=T["accent_text"],
        bbox={
            "boxstyle": "round,pad=0.45,rounding_size=0.25",
            "facecolor": T["surface"],
            "edgecolor": T["rule"],
            "linewidth": 1.2,
        },
    )

    fig.text(
        0.036, 0.858,
        "Qwen3-Embedding-8B Across 8, 12 & 24 GiB GPUs",
        fontsize=26.5, fontweight="bold", color=T["text"], ha="left", va="center",
    )
    fig.text(
        0.036, 0.808,
        "Live-verified Keystone recipes · Peak VRAM footprint, BF16 cosine parity & peak 512-token throughput",
        fontsize=13.5, color=T["muted"], ha="left", va="center",
    )

    # Top divider
    div = fig.add_axes([0.036, 0.773, 0.928, 0.0018])
    div.set_facecolor(T["rule"])
    div.set_xticks([]); div.set_yticks([])
    for s in div.spines.values():
        s.set_visible(False)

    # Left card: Peak VRAM horizontal bar chart + inline parity & throughput
    add_card(fig, 0.036, 0.095, 0.585, 0.652, T)

    fig.text(
        0.056, 0.716, "Peak VRAM vs. GPU Tier Floor",
        fontsize=14.5, fontweight="bold", color=T["text"], ha="left", va="center", zorder=3,
    )
    fig.text(
        0.056, 0.686, "All 6 configs pass Keystone POST /v1/embeddings contract & score 8/8 (MRR 1.0)",
        fontsize=10.2, color=T["muted"], ha="left", va="center", zorder=3,
    )

    # Engine legend pills inside left card (top-right of card, well within x=0.605)
    leg_items = [("llama.cpp", T["llamacpp"]), ("vLLM 0.35", T["vllm"]), ("SGLang 1.0.1", T["sglang"])]
    lx = 0.382
    for lname, lcol in leg_items:
        fig.text(
            lx, 0.716, "■", fontsize=11, color=lcol, ha="left", va="center", zorder=4,
        )
        fig.text(
            lx + 0.012, 0.716, lname, fontsize=9.6, fontweight="bold", color=T["muted"],
            ha="left", va="center", zorder=4,
        )
        lx += 0.075

    # Bar chart axes inside left card
    ax = fig.add_axes([0.195, 0.165, 0.405, 0.465], facecolor=T["surface"])
    ax.set_zorder(3)

    n = len(entries)
    ys = list(range(n))
    vrams = [e["vram_peak"] for e in entries]
    colors = [T[e["engine"]] for e in entries]

    # Reference GPU tier lines (8, 12, 24 GiB)
    for tier_gb, tlbl in [(8, "8 GiB"), (12, "12 GiB"), (24, "24 GiB")]:
        ax.axvline(tier_gb, color=T["ref_line"], linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
        ax.text(
            tier_gb, -0.68, tlbl,
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=T["muted"],
        )

    bar_h = 0.56
    bars = ax.barh(ys, vrams, height=bar_h, color=colors, edgecolor="none", zorder=2)

    ax.set_yticks(ys)
    ax.set_yticklabels(["" for _ in entries])
    ax.invert_yaxis()
    ax.set_xlim(0, 34.5)
    ax.set_xticks([0, 8, 12, 16, 24])
    ax.set_xticklabels(["0", "8 GiB", "12 GiB", "16 GiB", "24 GiB"], fontsize=9.8, color=T["muted"])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=T["muted"], length=3)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(T["rule"])
    ax.spines["bottom"].set_linewidth(1.0)

    # Custom two-line y labels + value labels + inline parity/speed annotations
    for i, e in enumerate(entries):
        # Left two-line label
        ax.text(
            -0.65, i - 0.11, e["label"],
            ha="right", va="center", fontsize=10.3, fontweight="bold", color=T["text"],
        )
        ax.text(
            -0.65, i + 0.17, e["sub"],
            ha="right", va="center", fontsize=8.8, color=T["muted"],
        )

        v = e["vram_peak"]
        # Put VRAM bold inside bar if wide enough (>= 7.2 GiB), else right outside
        if v >= 7.2:
            bar_txt_color = "#ffffff" if (theme_name == "light" or e["engine"] != "vllm") else "#0b0e14"
            if theme_name == "dark" and e["engine"] in ("vllm", "llamacpp", "sglang"):
                bar_txt_color = "#0b0e14"
            ax.text(
                v - 0.45, i, f"{v:.2f} GiB",
                ha="right", va="center", fontsize=9.8, fontweight="bold", color=bar_txt_color, zorder=4,
            )
            ann_x = v + 0.55
            cos_txt = "BF16 ref" if e["cos"] == 1.0 else f"{e['cos']:.4f} cos"
            ann_text = f"{cos_txt} · {fmt_k(e['peak_tps'])}"
        else:
            ann_x = v + 0.45
            cos_txt = f"{e['cos']:.4f} cos"
            ann_text = f"{v:.2f} GiB  ({cos_txt} · {fmt_k(e['peak_tps'])})"

        ax.text(
            ann_x, i, ann_text,
            ha="left", va="center", fontsize=9.3, fontweight="bold",
            color=T["accent_text"] if e["peak_tps"] >= 15000 else T["text"],
            bbox={"facecolor": T["surface"], "edgecolor": "none", "pad": 1.2},
            zorder=4,
        )

    fig.text(
        0.056, 0.115,
        "*Cosine parity measured across 24 pinned multilingual/code/technical vectors vs. vLLM BF16 reference. Peak throughput at ~512 tok/input.",
        fontsize=8.6, style="italic", color=T["muted"], ha="left", va="center", zorder=3,
    )

    # Right column: 3 insight cards
    rx = 0.640
    rw = 0.324
    ch = 0.203
    gap = 0.0215

    q4 = entries[1]
    awq8 = entries[0]
    q8 = entries[3]
    awq12 = entries[2]
    vbf = entries[4]
    sbf = entries[5]

    cards = [
        (
            "1 · SMALLEST CARD FLOOR (8 GiB)",
            f"{awq8['vram_peak']:.2f}–{q4['vram_peak']:.2f} GiB peak",
            T["llamacpp"],
            f"llama.cpp Q4_K_M ({q4['vram_peak']:.2f} GiB, 1×8k) holds {q4['cos']:.4f} cosine vs. BF16 with 5 s warm start. vLLM AWQ-INT4 runs at {awq8['vram_peak']:.2f} GiB (4k eager) with Matryoshka.",
            "Strict 8 GiB fit · 8/8 retrieval (MRR 1.0).",
        ),
        (
            "2 · 12 GiB CHOICE: PARITY VS. SPEED",
            f"{q8['cos']:.4f} cos  vs  {fmt_k(awq12['peak_tps'])}",
            T["accent_text"],
            f"llama.cpp Q8_0 ({q8['vram_peak']:.2f} GiB, 2×8k) is near-lossless vs. BF16. vLLM AWQ-INT4 ({awq12['vram_peak']:.2f} GiB, 16k) adds MRL & 4.5× C4 throughput ({awq12['cos']:.4f} cos).",
            "Pick Q8_0 for vector fidelity, AWQ for high concurrency.",
        ),
        (
            "3 · FULL 32K BF16 & DEEP PARKING",
            f"{fmt_k(sbf['peak_tps'])}  ·  {vbf['park']['parked_vram_mib']} MiB parked",
            T["sglang"],
            f"SGLang 1.0.1 leads speed ({fmt_k(sbf['peak_tps'])}, {sbf['cos']:.4f} cos, restart_only). vLLM 0.35 fits 24 GiB cleanly ({vbf['vram_peak']:.2f} GiB) & deep-parks to {vbf['park']['parked_vram_mib']} MiB.",
            f"Auto-wakes in {vbf['park']['wake_s']} s ({awq12['park']['wake_s']} s AWQ) · wake canary PASS.",
        ),
    ]

    top_y = 0.747 - ch
    for idx, (kicker, big, big_col, body, takeaway) in enumerate(cards):
        cy = top_y - idx * (ch + gap)
        add_card(fig, rx, cy, rw, ch, T)
        fig.text(
            rx + 0.016, cy + ch - 0.028, kicker,
            fontsize=9.5, fontweight="bold", color=T["muted"], ha="left", va="center", zorder=3,
        )
        fig.text(
            rx + 0.016, cy + ch - 0.068, big,
            fontsize=17, fontweight="bold", color=big_col, ha="left", va="center", zorder=3,
        )
        wrapped_body = textwrap.fill(body, width=54)
        fig.text(
            rx + 0.016, cy + ch - 0.123, wrapped_body,
            fontsize=9.3, color=T["text"], ha="left", va="center", linespacing=1.38,
            zorder=3,
        )
        fig.text(
            rx + 0.016, cy + 0.026, takeaway,
            fontsize=9.5, fontweight="bold", color=T["accent_text"], ha="left", va="center", zorder=3,
        )

    # Bottom divider & footer
    fdiv = fig.add_axes([0.036, 0.065, 0.928, 0.0015])
    fdiv.set_facecolor(T["rule"])
    fdiv.set_xticks([]); fdiv.set_yticks([])
    for s in fdiv.spines.values():
        s.set_visible(False)

    fig.text(
        0.036, 0.036,
        "Qwen/Qwen3-Embedding-8B (4096-d, MRL 32–4096) · Keystone 0.6.0 · llama.cpp d5a0235 · vLLM 0.35.0 · SGLang 1.0.1 · 1× RTX 3090 24 GB",
        fontsize=9.8, color=T["muted"], ha="left", va="center",
    )
    fig.text(
        0.964, 0.036,
        "github.com/shardiolabs/recipes · 2026-12-23",
        fontsize=10.2, fontweight="bold", color=T["muted"], ha="right", va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=T["bg"])
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    data = load_data()
    draw_hero(data, "light", CHARTS / "qwen3-embedding-8b-tiers-light.png")
    draw_hero(data, "dark", CHARTS / "qwen3-embedding-8b-tiers-dark.png")


if __name__ == "__main__":
    main()
