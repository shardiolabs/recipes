#!/usr/bin/env python3
"""Render Shardio Labs branded BGE-M3 VRAM-tier charts (light Fog & dark Ink)."""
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
        "bg": "#f2f4f7", "surface": "#ffffff", "text": "#0b0e14", "muted": "#5b6476",
        "rule": "#dce1ea", "accent_text": "#8a5a00", "llamacpp": "#0c6a48",
        "vllm": "#e59b00", "ref_line": "#94a3b8",
        "logo": ASSETS / "shardiolabs-header-light.webp",
    },
    "dark": {
        "bg": "#0b0e14", "surface": "#131821", "text": "#f2f4f7", "muted": "#8a93a6",
        "rule": "#252c38", "accent_text": "#ffb224", "llamacpp": "#3fd08f",
        "vllm": "#ffb224", "ref_line": "#475569",
        "logo": ASSETS / "shardiolabs-header-dark.webp",
    },
}


def load_data() -> dict:
    def load_entry(key, label, sub, engine_key, bench_path, parity_path, parity_key, park_path=None):
        b = json.loads(bench_path.read_text())
        par = json.loads(parity_path.read_text())[parity_key]
        p = json.loads(park_path.read_text()) if park_path and park_path.exists() else None
        return {
            "key": key, "label": label, "sub": sub, "engine": engine_key,
            "vram_peak": b["vram_peak_gib"], "cos": par["mean_cos"],
            "peak_tps": max(r["agg_tokens_per_s"] for r in b["concurrency"] if r["batch_size"] == 16),
            "c4_tps": next(r["agg_tokens_per_s"] for r in b["concurrency"] if r["batch_size"] == 16 and r["clients"] == 4),
            "short_ips": next(r["inputs_per_s"] for r in b["latency_matrix"] if r["target_tokens"] == 32 and r["batch_size"] == 64),
            "park": p,
        }

    entries = [
        load_entry(
            "llamacpp_q8", "llama.cpp · Q8_0", "4 GiB tier · 2×8k · CLS pooling", "llamacpp",
            REPO / "llamacpp/bge-m3-q8_0-4gib/bench/results.json",
            REPO / "llamacpp/bge-m3-q8_0-4gib/bench/parity-vs-ref.json",
            "bge-m3-llamacpp-q8-4gib",
        ),
        load_entry(
            "llamacpp_fp16", "llama.cpp · FP16", "4 GiB tier · 2×8k · CLS pooling", "llamacpp",
            REPO / "llamacpp/bge-m3-fp16-4gib/bench/results.json",
            REPO / "llamacpp/bge-m3-fp16-4gib/bench/parity-vs-ref.json",
            "bge-m3-llamacpp-fp16-4gib",
        ),
        load_entry(
            "vllm_6gib", "vLLM 0.35 · Safetensors", "6 GiB tier · 8k · deep park (6 s)", "vllm",
            REPO / "vllm/bge-m3-6gib/bench/results.json",
            REPO / "vllm/bge-m3-6gib/bench/parity-vs-ref.json",
            "bge-m3-vllm-6gib",
            REPO / "vllm/bge-m3-6gib/bench/park.json",
        ),
    ]
    return {"entries": entries, "by_key": {e["key"]: e for e in entries}}


def add_logo(fig, logo_path: Path):
    im = Image.open(logo_path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    oi = OffsetImage(im, zoom=34.0 / float(im.size[1]))
    fig.add_artist(AnnotationBbox(oi, (0.036, 0.935), xycoords="figure fraction", box_alignment=(0.0, 0.5), frameon=False))


def add_card(fig, x, y, w, h, T):
    fig.add_artist(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure, facecolor=T["surface"], edgecolor=T["rule"], linewidth=1.3, zorder=1,
    ))


def draw(data: dict, theme_name: str, out_path: Path):
    T = THEMES[theme_name]
    entries, by_key = data["entries"], data["by_key"]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=T["bg"])

    add_logo(fig, T["logo"])
    fig.text(
        0.964, 0.935, "KEYSTONE 0.6.0 · api: embeddings · 1× RTX 3090 24 GB",
        ha="right", va="center", fontsize=11, fontweight="bold", color=T["accent_text"],
        bbox={"boxstyle": "round,pad=0.45,rounding_size=0.25", "facecolor": T["surface"], "edgecolor": T["rule"], "linewidth": 1.2},
    )
    fig.text(0.036, 0.858, "BAAI/bge-m3 Across 4 & 6 GiB GPUs", fontsize=26.0, fontweight="bold", color=T["text"], ha="left", va="center")
    fig.text(0.036, 0.808, "Live-verified Keystone recipes · Sub-2 GiB peak VRAM, bit-exact safetensors repack & 72.7k tok/s uncached", fontsize=13.2, color=T["muted"], ha="left", va="center")

    div = fig.add_axes([0.036, 0.773, 0.928, 0.0018])
    div.set_facecolor(T["rule"]); div.set_xticks([]); div.set_yticks([])
    for s in div.spines.values(): s.set_visible(False)

    add_card(fig, 0.036, 0.095, 0.585, 0.652, T)
    fig.text(0.056, 0.716, "Peak VRAM vs. Uncached Throughput", fontsize=14.5, fontweight="bold", color=T["text"], ha="left", va="center", zorder=3)
    fig.text(0.056, 0.686, "All 3 configs clear strict 4–6 GiB default admission & score 8/8 (MRR 1.0) on retrieval", fontsize=10.2, color=T["muted"], ha="left", va="center", zorder=3)

    lx = 0.445
    for lname, lcol in [("llama.cpp", T["llamacpp"]), ("vLLM 0.35", T["vllm"])]:
        fig.text(lx, 0.716, "■", fontsize=11, color=lcol, ha="left", va="center", zorder=4)
        fig.text(lx + 0.012, 0.716, lname, fontsize=9.6, fontweight="bold", color=T["muted"], ha="left", va="center", zorder=4)
        lx += 0.078

    ax = fig.add_axes([0.205, 0.185, 0.395, 0.435], facecolor=T["surface"])
    ax.set_zorder(3)
    ys = list(range(len(entries)))
    for gb, lbl in [(2, "2 GiB"), (4, "4 GiB"), (6, "6 GiB")]:
        ax.axvline(gb, color=T["ref_line"], linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
        ax.text(gb, -0.52, lbl, ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=T["muted"])

    ax.barh(ys, [e["vram_peak"] for e in entries], height=0.45, color=[T[e["engine"]] for e in entries], edgecolor="none", zorder=2)
    ax.set_yticks(ys); ax.set_yticklabels(["" for _ in entries]); ax.invert_yaxis()
    ax.set_xlim(0, 6.4); ax.set_xticks([0, 1, 2, 4, 6])
    ax.set_xticklabels(["0", "1 GiB", "2 GiB", "4 GiB", "6 GiB"], fontsize=9.8, color=T["muted"])
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=T["muted"], length=3)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(T["rule"]); ax.spines["bottom"].set_linewidth(1.0)

    for i, e in enumerate(entries):
        ax.text(-0.14, i - 0.09, e["label"], ha="right", va="center", fontsize=10.2, fontweight="bold", color=T["text"])
        ax.text(-0.14, i + 0.14, e["sub"], ha="right", va="center", fontsize=8.5, color=T["muted"])
        v = e["vram_peak"]
        cos_t = "ref" if e["cos"] == 1.0 else f"{e['cos']:.5f} cos"
        spd_t = f"{e['peak_tps']/1000:.1f}k tok/s"
        ax.text(v + 0.12, i, f"{v:.2f} GiB ({cos_t} · {spd_t})", ha="left", va="center", fontsize=9.4, fontweight="bold",
                color=T["accent_text"] if e["peak_tps"] >= 60000 else T["text"],
                bbox={"facecolor": T["surface"], "edgecolor": "none", "pad": 1.2}, zorder=4)

    min_s = min(e["short_ips"] for e in entries)
    max_s = max(e["short_ips"] for e in entries)
    fig.text(0.056, 0.115, f"*Physical peak VRAM; tiers reflect default Keystone admission. Peak uncached ~747t×16; 36t×64 hits {min_s:.0f}–{max_s:.0f} inp/s.",
             fontsize=8.2, style="italic", color=T["muted"], ha="left", va="center", zorder=3)

    q8, fp16, v6 = by_key["llamacpp_q8"], by_key["llamacpp_fp16"], by_key["vllm_6gib"]
    spd_ratio = v6["c4_tps"] / fp16["c4_tps"]
    short_ratio = v6["short_ips"] / fp16["short_ips"]
    cards = [
        ("1 · SUB-1 GiB PHYSICAL FLOOR", f"{q8['vram_peak']:.2f}–{fp16['vram_peak']:.2f} GiB peak", T["llamacpp"],
         f"llama.cpp Q8_0 ({q8['vram_peak']:.2f} GiB) and FP16 ({fp16['vram_peak']:.2f} GiB, {fp16['cos']:.5f} cos) clear strict 4 GiB admission with CLS pooling & 8,192 ctx.",
         f"{fp16['c4_tps']/1000:.1f}k tok/s uncached · 8/8 retrieval (MRR 1.0)."),
        ("2 · VLLM HITS 72.7k TOK/S", f"{v6['peak_tps']/1000:.1f}k tok/s  ·  {v6['short_ips']:.0f} inp/s", T["accent_text"],
         f"vLLM 0.35 runs {spd_ratio:.1f}× faster than llama.cpp at C4 and {short_ratio:.1f}× faster on 36t×64 short batches, peaking at just {v6['vram_peak']:.2f} GiB physical VRAM.",
         f"Deep-parks to {v6['park']['parked_vram_mib']} MiB · {v6['park']['wake_s']} s auto-wake."),
        ("3 · BIT-EXACT SAFETENSORS REPACK", "391/391 tensors · 0.0 diff", T["vllm"],
         "Upstream BAAI/bge-m3 ships pytorch_model.bin only. shardiolabs/bge-m3-safetensors converts all 567.8M params losslessly (MIT license, script included).",
         "SGLang 1.0.1 failed XLMRoberta probe — use vLLM."),
    ]
    rx, rw, ch, gap = 0.640, 0.324, 0.203, 0.0215
    top_y = 0.747 - ch
    for idx, (kicker, big, col, body, take) in enumerate(cards):
        cy = top_y - idx * (ch + gap)
        add_card(fig, rx, cy, rw, ch, T)
        fig.text(rx + 0.016, cy + ch - 0.028, kicker, fontsize=9.5, fontweight="bold", color=T["muted"], ha="left", va="center", zorder=3)
        fig.text(rx + 0.016, cy + ch - 0.068, big, fontsize=17, fontweight="bold", color=col, ha="left", va="center", zorder=3)
        fig.text(rx + 0.016, cy + ch - 0.123, textwrap.fill(body, width=54), fontsize=9.2, color=T["text"], ha="left", va="center", linespacing=1.36, zorder=3)
        fig.text(rx + 0.016, cy + 0.026, take, fontsize=9.5, fontweight="bold", color=T["accent_text"], ha="left", va="center", zorder=3)

    fdiv = fig.add_axes([0.036, 0.065, 0.928, 0.0015])
    fdiv.set_facecolor(T["rule"]); fdiv.set_xticks([]); fdiv.set_yticks([])
    for s in fdiv.spines.values(): s.set_visible(False)
    fig.text(0.036, 0.036, "BAAI/bge-m3 (1024-d, 8k ctx, MIT) · Keystone 0.6.0 · llama.cpp a08d6ab · vLLM 0.35.0 · 1× RTX 3090 24 GB", fontsize=9.8, color=T["muted"], ha="left", va="center")
    fig.text(0.964, 0.036, "github.com/shardiolabs/recipes · 2026-12-26", fontsize=10.2, fontweight="bold", color=T["muted"], ha="right", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=T["bg"])
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    d = load_data()
    draw(d, "light", CHARTS / "bge-m3-tiers-light.png")
    draw(d, "dark", CHARTS / "bge-m3-tiers-dark.png")


if __name__ == "__main__":
    main()
