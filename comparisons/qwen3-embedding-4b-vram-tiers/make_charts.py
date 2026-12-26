#!/usr/bin/env python3
"""Render Shardio Labs branded Qwen3-Embedding-4B VRAM-tier charts (light Fog & dark Ink).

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
    def uncached_512_tps(bench: dict) -> float:
        vals = [r["agg_tokens_per_s"] for r in bench["concurrency"] if r["batch_size"] == 16]
        vals += [
            r["tokens_per_s"]
            for r in bench["latency_matrix"]
            if r["target_tokens"] == 512 and r["batch_size"] == 16 and "tokens_per_s" in r
        ]
        return max(vals)

    def short_batch_ips(bench: dict) -> float:
        rows = [
            r["inputs_per_s"]
            for r in bench["latency_matrix"]
            if r["target_tokens"] == 32 and r["batch_size"] == 64 and "inputs_per_s" in r
        ]
        return rows[0] if rows else 0.0

    def load_entry(
        key: str,
        label: str,
        sub: str,
        engine_key: str,
        tier: str,
        bench_path: Path,
        parity_path: Path,
        parity_key: str,
        park_path: Path | None = None,
    ):
        b = json.loads(bench_path.read_text())
        parity = json.loads(parity_path.read_text())
        p = json.loads(park_path.read_text()) if park_path and park_path.exists() else None
        return {
            "key": key,
            "label": label,
            "sub": sub,
            "engine": engine_key,
            "tier": tier,
            "vram_idle": b["vram_idle_gib"],
            "vram_peak": b["vram_peak_gib"],
            "cos": parity[parity_key]["mean_cos"],
            "top1": b["retrieval"]["top1"],
            "margin": b["retrieval"]["mean_margin"],
            "uncached_512_tps": uncached_512_tps(b),
            "short_64_ips": short_batch_ips(b),
            "park": p,
        }

    entries = [
        load_entry(
            "llamacpp_q4km_6gib",
            "llama.cpp · Q4_K_M",
            "6 GiB tier · 2×8k · q8_0 KV",
            "llamacpp", "6 GiB",
            REPO / "llamacpp/qwen3-embedding-4b-q4km-6gib/bench/results.json",
            REPO / "llamacpp/qwen3-embedding-4b-q4km-6gib/bench/parity-vs-bf16.json",
            "qwen3-emb-4b-q4km-6gib",
        ),
        load_entry(
            "vllm_awq_8gib",
            "vLLM 0.35 · AWQ-INT4",
            "8 GiB tier · 8k · MRL · 5 s wake",
            "vllm", "8 GiB",
            REPO / "vllm/qwen3-embedding-4b-awq-12gib/bench/results-8gib.json",
            REPO / "vllm/qwen3-embedding-4b-awq-12gib/bench/parity-vs-bf16.json",
            "qwen3-emb-4b-vllm-awq-8gib",
            REPO / "vllm/qwen3-embedding-4b-awq-12gib/bench/park-8gib.json",
        ),
        load_entry(
            "llamacpp_q8_8gib",
            "llama.cpp · Q8_0",
            "8 GiB tier · 2×8k · q8_0 KV",
            "llamacpp", "8 GiB",
            REPO / "llamacpp/qwen3-embedding-4b-q8_0-8gib/bench/results.json",
            REPO / "llamacpp/qwen3-embedding-4b-q8_0-8gib/bench/parity-vs-bf16.json",
            "qwen3-emb-4b-q8-8gib",
        ),
        load_entry(
            "vllm_awq_12gib",
            "vLLM 0.35 · AWQ-INT4",
            "12 GiB tier · 16k · MRL · 6 s wake",
            "vllm", "12 GiB",
            REPO / "vllm/qwen3-embedding-4b-awq-12gib/bench/results.json",
            REPO / "vllm/qwen3-embedding-4b-awq-12gib/bench/parity-vs-bf16.json",
            "qwen3-emb-4b-vllm-awq-12gib",
            REPO / "vllm/qwen3-embedding-4b-awq-12gib/bench/park.json",
        ),
        load_entry(
            "vllm_bf16_16gib",
            "vLLM 0.35 · BF16",
            "16 GiB tier · 16k · MRL · deep park",
            "vllm", "16 GiB",
            REPO / "vllm/qwen3-embedding-4b-bf16-16gib/bench/results.json",
            REPO / "vllm/qwen3-embedding-4b-bf16-16gib/bench/parity-vs-bf16.json",
            "qwen3-emb-4b-vllm-bf16-16gib",
            REPO / "vllm/qwen3-embedding-4b-bf16-16gib/bench/park.json",
        ),
        load_entry(
            "vllm_bf16_24gib",
            "vLLM 0.35 · BF16",
            "24 GiB tier · 32k · MRL · deep park",
            "vllm", "24 GiB",
            REPO / "vllm/qwen3-embedding-4b-bf16-24gib/bench/results.json",
            REPO / "vllm/qwen3-embedding-4b-bf16-24gib/bench/parity-vs-bf16.json",
            "qwen3-emb-4b-vllm-bf16-24gib",
            REPO / "vllm/qwen3-embedding-4b-bf16-24gib/bench/park.json",
        ),
        load_entry(
            "sglang_bf16_24gib",
            "SGLang 1.0.1 · BF16",
            "24 GiB tier · 32k · MRL · restart_only",
            "sglang", "24 GiB",
            REPO / "sglang/qwen3-embedding-4b-bf16-24gib/bench/results.json",
            REPO / "sglang/qwen3-embedding-4b-bf16-24gib/bench/parity-vs-bf16.json",
            "qwen3-emb-4b-sglang-bf16-24gib",
        ),
    ]
    bf16_8b_bench = json.loads((REPO / "vllm/qwen3-embedding-8b-bf16-24gib/bench/results.json").read_text())
    bf16_8b_c4 = next(
        r["agg_tokens_per_s"]
        for r in bf16_8b_bench["concurrency"]
        if r["batch_size"] == 16 and r["clients"] == 4
    )
    bf16_4b_bench = json.loads((REPO / "vllm/qwen3-embedding-4b-bf16-24gib/bench/results.json").read_text())
    bf16_4b_c4 = next(
        r["agg_tokens_per_s"]
        for r in bf16_4b_bench["concurrency"]
        if r["batch_size"] == 16 and r["clients"] == 4
    )
    return {
        "entries": entries,
        "by_key": {e["key"]: e for e in entries},
        "ratio_vs_8b": bf16_4b_c4 / bf16_8b_c4,
    }


def add_logo(fig, logo_path: Path, x: float = 0.036, y: float = 0.935, target_h_px: int = 34):
    im = Image.open(logo_path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    _, h = im.size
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
    by_key = data["by_key"]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=T["bg"])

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
        "Qwen3-Embedding-4B Across 6, 8, 12, 16 & 24 GiB GPUs",
        fontsize=25.5, fontweight="bold", color=T["text"], ha="left", va="center",
    )
    fig.text(
        0.036, 0.808,
        "Live-verified Keystone recipes · Physical peak VRAM, default admission tier, BF16 parity & uncached throughput",
        fontsize=13.2, color=T["muted"], ha="left", va="center",
    )

    div = fig.add_axes([0.036, 0.773, 0.928, 0.0018])
    div.set_facecolor(T["rule"])
    div.set_xticks([]); div.set_yticks([])
    for s in div.spines.values():
        s.set_visible(False)

    add_card(fig, 0.036, 0.095, 0.585, 0.652, T)

    fig.text(
        0.056, 0.716, "Peak VRAM vs. GPU Tier Floor",
        fontsize=14.5, fontweight="bold", color=T["text"], ha="left", va="center", zorder=3,
    )
    fig.text(
        0.056, 0.686,
        "All 7 configs verified on POST /v1/embeddings & score 8/8 (MRR 1.0) on retrieval",
        fontsize=10.2, color=T["muted"], ha="left", va="center", zorder=3,
    )

    leg_items = [("llama.cpp", T["llamacpp"]), ("vLLM 0.35", T["vllm"]), ("SGLang 1.0.1", T["sglang"])]
    lx = 0.382
    for lname, lcol in leg_items:
        fig.text(lx, 0.716, "■", fontsize=11, color=lcol, ha="left", va="center", zorder=4)
        fig.text(
            lx + 0.012, 0.716, lname, fontsize=9.6, fontweight="bold", color=T["muted"],
            ha="left", va="center", zorder=4,
        )
        lx += 0.075

    ax = fig.add_axes([0.195, 0.165, 0.405, 0.468], facecolor=T["surface"])
    ax.set_zorder(3)

    n = len(entries)
    ys = list(range(n))
    vrams = [e["vram_peak"] for e in entries]
    colors = [T[e["engine"]] for e in entries]

    for tier_gb, tlbl in [(6, "6 GiB"), (8, "8 GiB"), (12, "12 GiB"), (16, "16 GiB")]:
        ax.axvline(tier_gb, color=T["ref_line"], linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
        ax.text(
            tier_gb, -0.68, tlbl,
            ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=T["muted"],
        )

    ax.barh(ys, vrams, height=0.58, color=colors, edgecolor="none", zorder=2)

    ax.set_yticks(ys)
    ax.set_yticklabels(["" for _ in entries])
    ax.invert_yaxis()
    ax.set_xlim(0, 26.5)
    ax.set_xticks([0, 6, 8, 12, 16])
    ax.set_xticklabels(["0", "6 GiB", "8 GiB", "12 GiB", "16 GiB"], fontsize=9.8, color=T["muted"])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=T["muted"], length=3)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(T["rule"])
    ax.spines["bottom"].set_linewidth(1.0)

    bar_txt_color = "#ffffff" if theme_name == "light" else "#0b0e14"
    for i, e in enumerate(entries):
        ax.text(
            -0.45, i - 0.12, e["label"],
            ha="right", va="center", fontsize=9.9, fontweight="bold", color=T["text"],
        )
        ax.text(
            -0.45, i + 0.17, e["sub"],
            ha="right", va="center", fontsize=8.4, color=T["muted"],
        )

        v = e["vram_peak"]
        cos_txt = "BF16 ref" if e["cos"] == 1.0 else f"{e['cos']:.4f} cos"
        spd_txt = f"{fmt_k(e['uncached_512_tps'])}"
        if v >= 5.5:
            ax.text(
                v - 0.32, i, f"{v:.2f} GiB",
                ha="right", va="center", fontsize=9.2, fontweight="bold", color=bar_txt_color, zorder=4,
            )
            ann_x = v + 0.40
            ann_text = f"{cos_txt} · {spd_txt}"
        else:
            ann_x = v + 0.35
            ann_text = f"{v:.2f} GiB ({cos_txt} · {spd_txt})"

        ax.text(
            ann_x, i, ann_text,
            ha="left", va="center", fontsize=8.9, fontweight="bold",
            color=T["accent_text"] if e["uncached_512_tps"] >= 8700 else T["text"],
            bbox={"facecolor": T["surface"], "edgecolor": "none", "pad": 1.1},
            zorder=4,
        )

    min_short = min(e["short_64_ips"] for e in entries)
    max_short = max(e["short_64_ips"] for e in entries)
    fig.text(
        0.056, 0.115,
        f"*Physical peak VRAM; tiers reflect default Keystone admission. Peak uncached ~512t×16; 32t×64 hits {min_short:.0f}–{max_short:.0f} inp/s.",
        fontsize=8.2, style="italic", color=T["muted"], ha="left", va="center", zorder=3,
    )

    rx = 0.640
    rw = 0.324
    ch = 0.203
    gap = 0.0215

    q4 = by_key["llamacpp_q4km_6gib"]
    awq8 = by_key["vllm_awq_8gib"]
    q8 = by_key["llamacpp_q8_8gib"]
    awq12 = by_key["vllm_awq_12gib"]
    vbf16 = by_key["vllm_bf16_16gib"]
    vbf24 = by_key["vllm_bf16_24gib"]

    short_ratio_8 = awq8["short_64_ips"] / q8["short_64_ips"]
    ratio_vs_8b = data["ratio_vs_8b"]

    cards = [
        (
            "1 · 6–8 GiB ENTRY FLOOR",
            f"{awq8['vram_peak']:.2f}–{q8['vram_peak']:.2f} GiB peak",
            T["llamacpp"],
            f"llama.cpp Q4_K_M ({q4['vram_peak']:.2f} GiB peak, 4.98 GiB decl.) fits 6 GiB ({q4['cos']:.4f} cos). On 8 GiB, vLLM AWQ 8k ({awq8['vram_peak']:.2f} GiB) adds MRL, {awq8['park']['wake_s']} s wake & {short_ratio_8:.1f}× batching.",
            "Strict 6 & 8 GiB admission · 8/8 retrieval (MRR 1.0).",
        ),
        (
            "2 · 8–12 GiB: PARITY VS. BATCHING",
            f"{q8['cos']:.4f} cos  vs  {awq12['short_64_ips']:.0f} inp/s",
            T["accent_text"],
            f"llama.cpp Q8_0 ({q8['vram_peak']:.2f} GiB, 8 GiB tier) is near-lossless vs. BF16. vLLM AWQ 16k ({awq12['vram_peak']:.2f} GiB, 12 GiB tier) hits {awq12['short_64_ips']:.0f} inp/s with {awq12['park']['wake_s']} s deep-park wake.",
            f"{q8['uncached_512_tps']/1000:.1f}k–{awq12['uncached_512_tps']/1000:.1f}k tok/s uncached across 8–12 GiB.",
        ),
        (
            "3 · UNQUANTIZED BF16 ON 16–24 GiB",
            f"{vbf24['uncached_512_tps']/1000:.1f}k tok/s  ·  {vbf24['park']['parked_vram_mib']} MiB parked",
            T["sglang"],
            f"Official BF16 fits 16 GiB at 16k ({vbf16['vram_peak']:.2f} GiB peak, 12.19 GiB startup) and 24 GiB at full 32k ({vbf24['vram_peak']:.2f} GiB) — {ratio_vs_8b:.2f}× faster than 8B BF16 on the same RTX 3090.",
            f"vLLM deep-parks to {vbf24['park']['parked_vram_mib']} MiB · {vbf24['park']['wake_s']} s auto-wake.",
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
            fontsize=9.2, color=T["text"], ha="left", va="center", linespacing=1.36,
            zorder=3,
        )
        fig.text(
            rx + 0.016, cy + 0.026, takeaway,
            fontsize=9.5, fontweight="bold", color=T["accent_text"], ha="left", va="center", zorder=3,
        )

    fdiv = fig.add_axes([0.036, 0.065, 0.928, 0.0015])
    fdiv.set_facecolor(T["rule"])
    fdiv.set_xticks([]); fdiv.set_yticks([])
    for s in fdiv.spines.values():
        s.set_visible(False)

    fig.text(
        0.036, 0.036,
        "Qwen/Qwen3-Embedding-4B (2560-d, MRL 32–2560) · Keystone 0.6.0 · llama.cpp 9835ebd · vLLM 0.35.0 · SGLang 1.0.1 · 1× RTX 3090 24 GB",
        fontsize=9.8, color=T["muted"], ha="left", va="center",
    )
    fig.text(
        0.964, 0.036,
        "github.com/shardiolabs/recipes · 2026-12-26",
        fontsize=10.2, fontweight="bold", color=T["muted"], ha="right", va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=T["bg"])
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    data = load_data()
    draw_hero(data, "light", CHARTS / "qwen3-embedding-4b-tiers-light.png")
    draw_hero(data, "dark", CHARTS / "qwen3-embedding-4b-tiers-dark.png")


if __name__ == "__main__":
    main()
