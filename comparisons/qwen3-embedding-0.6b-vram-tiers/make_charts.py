#!/usr/bin/env python3
"""Render Shardio Labs branded Qwen3-Embedding-0.6B VRAM-tier charts (light Fog & dark Ink)."""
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
        "vllm": "#e59b00", "sglang": "#0284c7", "ref_line": "#94a3b8",
        "logo": ASSETS / "shardiolabs-header-light.webp",
    },
    "dark": {
        "bg": "#0b0e14", "surface": "#131821", "text": "#f2f4f7", "muted": "#8a93a6",
        "rule": "#252c38", "accent_text": "#ffb224", "llamacpp": "#3fd08f",
        "vllm": "#ffb224", "sglang": "#6ea8ff", "ref_line": "#475569",
        "logo": ASSETS / "shardiolabs-header-dark.webp",
    },
}


def load_data() -> dict:
    def peak_512_tps(bench: dict) -> float:
        return max(r["agg_tokens_per_s"] for r in bench["concurrency"] if r["batch_size"] == 16)

    def c4_512_tps(bench: dict) -> float:
        return next(r["agg_tokens_per_s"] for r in bench["concurrency"] if r["batch_size"] == 16 and r["clients"] == 4)

    def short_64_ips(bench: dict) -> float:
        return next(r["inputs_per_s"] for r in bench["latency_matrix"] if r["target_tokens"] == 32 and r["batch_size"] == 64)

    def load_entry(key, label, sub, engine_key, bench_path, parity_path, parity_key, park_path=None):
        b = json.loads(bench_path.read_text())
        par = json.loads(parity_path.read_text())[parity_key]
        p = json.loads(park_path.read_text()) if park_path and park_path.exists() else None
        return {
            "key": key, "label": label, "sub": sub, "engine": engine_key,
            "vram_peak": b["vram_peak_gib"], "cos": par["mean_cos"],
            "peak_tps": peak_512_tps(b), "c4_tps": c4_512_tps(b),
            "short_ips": short_64_ips(b), "park": p,
        }

    entries = [
        load_entry(
            "llamacpp_q8", "llama.cpp · Q8_0", "4 GiB tier · 2×8k · q8_0 KV", "llamacpp",
            REPO / "llamacpp/qwen3-embedding-0.6b-q8_0-4gib/bench/results.json",
            REPO / "llamacpp/qwen3-embedding-0.6b-q8_0-4gib/bench/parity-vs-bf16.json",
            "qwen3-emb-06b-q8-4gib",
        ),
        load_entry(
            "llamacpp_f16", "llama.cpp · F16", "4 GiB tier · 2×8k · q8_0 KV", "llamacpp",
            REPO / "llamacpp/qwen3-embedding-0.6b-f16-4gib/bench/results.json",
            REPO / "llamacpp/qwen3-embedding-0.6b-f16-4gib/bench/parity-vs-bf16.json",
            "qwen3-emb-06b-f16-4gib",
        ),
        load_entry(
            "vllm_6gib", "vLLM 0.35 · BF16", "6 GiB tier · 16k · MRL · 3 s wake", "vllm",
            REPO / "vllm/qwen3-embedding-0.6b-bf16-6gib/bench/results.json",
            REPO / "vllm/qwen3-embedding-0.6b-bf16-6gib/bench/parity-vs-bf16.json",
            "qwen3-emb-06b-vllm-bf16-6gib",
            REPO / "vllm/qwen3-embedding-0.6b-bf16-6gib/bench/park.json",
        ),
        load_entry(
            "vllm_8gib", "vLLM 0.35 · BF16", "8 GiB tier · 32k · MRL · 3 s wake", "vllm",
            REPO / "vllm/qwen3-embedding-0.6b-bf16-8gib/bench/results.json",
            REPO / "vllm/qwen3-embedding-0.6b-bf16-8gib/bench/parity-vs-bf16.json",
            "qwen3-emb-06b-vllm-bf16-8gib",
            REPO / "vllm/qwen3-embedding-0.6b-bf16-8gib/bench/park.json",
        ),
        load_entry(
            "sglang_8gib", "SGLang 1.0.1 · BF16", "8 GiB tier · 32k · MRL · restart_only", "sglang",
            REPO / "sglang/qwen3-embedding-0.6b-bf16-8gib/bench/results.json",
            REPO / "sglang/qwen3-embedding-0.6b-bf16-8gib/bench/parity-vs-bf16.json",
            "qwen3-emb-06b-sglang-bf16-8gib",
        ),
    ]
    b4 = json.loads((REPO / "vllm/qwen3-embedding-4b-bf16-24gib/bench/results.json").read_text())
    b8 = json.loads((REPO / "vllm/qwen3-embedding-8b-bf16-24gib/bench/results.json").read_text())
    c4_4b = next(r["agg_tokens_per_s"] for r in b4["concurrency"] if r["batch_size"] == 16 and r["clients"] == 4)
    c4_8b = next(r["agg_tokens_per_s"] for r in b8["concurrency"] if r["batch_size"] == 16 and r["clients"] == 4)
    by_key = {e["key"]: e for e in entries}
    return {
        "entries": entries, "by_key": by_key,
        "ratio_4b": by_key["vllm_8gib"]["c4_tps"] / c4_4b,
        "ratio_8b": by_key["vllm_8gib"]["c4_tps"] / c4_8b,
    }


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
    fig.text(0.036, 0.858, "Qwen3-Embedding-0.6B Across 4, 6 & 8 GiB GPUs", fontsize=26.0, fontweight="bold", color=T["text"], ha="left", va="center")
    fig.text(0.036, 0.808, "Live-verified Keystone recipes · Physical peak VRAM, default admission tier, BF16 parity & uncached throughput", fontsize=13.2, color=T["muted"], ha="left", va="center")

    div = fig.add_axes([0.036, 0.773, 0.928, 0.0018])
    div.set_facecolor(T["rule"]); div.set_xticks([]); div.set_yticks([])
    for s in div.spines.values(): s.set_visible(False)

    add_card(fig, 0.036, 0.095, 0.585, 0.652, T)
    fig.text(0.056, 0.716, "Peak VRAM vs. GPU Tier Floor", fontsize=14.5, fontweight="bold", color=T["text"], ha="left", va="center", zorder=3)
    fig.text(0.056, 0.686, "All 5 configs fit strict 4–8 GiB default admission & score 8/8 (MRR 1.0) on retrieval", fontsize=10.2, color=T["muted"], ha="left", va="center", zorder=3)

    lx = 0.382
    for lname, lcol in [("llama.cpp", T["llamacpp"]), ("vLLM 0.35", T["vllm"]), ("SGLang 1.0.1", T["sglang"])]:
        fig.text(lx, 0.716, "■", fontsize=11, color=lcol, ha="left", va="center", zorder=4)
        fig.text(lx + 0.012, 0.716, lname, fontsize=9.6, fontweight="bold", color=T["muted"], ha="left", va="center", zorder=4)
        lx += 0.075

    ax = fig.add_axes([0.195, 0.165, 0.405, 0.468], facecolor=T["surface"])
    ax.set_zorder(3)
    ys = list(range(len(entries)))
    for gb, lbl in [(4, "4 GiB"), (6, "6 GiB"), (8, "8 GiB")]:
        ax.axvline(gb, color=T["ref_line"], linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
        ax.text(gb, -0.58, lbl, ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=T["muted"])

    ax.barh(ys, [e["vram_peak"] for e in entries], height=0.52, color=[T[e["engine"]] for e in entries], edgecolor="none", zorder=2)
    ax.set_yticks(ys); ax.set_yticklabels(["" for _ in entries]); ax.invert_yaxis()
    ax.set_xlim(0, 12.2); ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xticklabels(["0", "2 GiB", "4 GiB", "6 GiB", "8 GiB"], fontsize=9.8, color=T["muted"])
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=T["muted"], length=3)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(T["rule"]); ax.spines["bottom"].set_linewidth(1.0)

    bar_txt = "#ffffff" if theme_name == "light" else "#0b0e14"
    for i, e in enumerate(entries):
        ax.text(-0.22, i - 0.10, e["label"], ha="right", va="center", fontsize=10.0, fontweight="bold", color=T["text"])
        ax.text(-0.22, i + 0.15, e["sub"], ha="right", va="center", fontsize=8.4, color=T["muted"])
        v = e["vram_peak"]
        cos_t = "BF16 ref" if e["cos"] == 1.0 else f"{e['cos']:.4f} cos"
        spd_t = f"{e['peak_tps']/1000:.1f}k tok/s"
        if v >= 3.2:
            ax.text(v - 0.16, i, f"{v:.2f} GiB", ha="right", va="center", fontsize=9.2, fontweight="bold", color=bar_txt, zorder=4)
            ann_x, ann_t = v + 0.18, f"{cos_t} · {spd_t}"
        else:
            ann_x, ann_t = v + 0.18, f"{v:.2f} GiB ({cos_t} · {spd_t})"
        ax.text(ann_x, i, ann_t, ha="left", va="center", fontsize=9.0, fontweight="bold",
                color=T["accent_text"] if e["peak_tps"] >= 44000 else T["text"],
                bbox={"facecolor": T["surface"], "edgecolor": "none", "pad": 1.1}, zorder=4)

    min_s = min(e["short_ips"] for e in entries)
    max_s = max(e["short_ips"] for e in entries)
    fig.text(0.056, 0.115, f"*Physical peak VRAM; tiers reflect default Keystone admission. Peak uncached ~512t×16; 32t×64 hits {min_s:.0f}–{max_s:.0f} inp/s.",
             fontsize=8.2, style="italic", color=T["muted"], ha="left", va="center", zorder=3)

    q8, f16, v6, v8, s8 = by_key["llamacpp_q8"], by_key["llamacpp_f16"], by_key["vllm_6gib"], by_key["vllm_8gib"], by_key["sglang_8gib"]
    cards = [
        ("1 · STRICT 4 GiB FLOOR", f"{q8['vram_peak']:.2f}–{f16['vram_peak']:.2f} GiB peak", T["llamacpp"],
         f"llama.cpp Q8_0 ({q8['vram_peak']:.2f} GiB) and F16 ({f16['vram_peak']:.2f} GiB) clear Keystone's 3.00 GiB 4 GiB limit with {q8['cos']:.4f}–{f16['cos']:.4f} cosine parity.",
         f"{q8['c4_tps']/1000:.1f}k–{f16['c4_tps']/1000:.1f}k tok/s uncached on 4 GiB cards."),
        ("2 · OFFICIAL BF16 ON 6–8 GiB", f"{v8['short_ips']:.0f} inp/s  ·  {v8['park']['wake_s']} s wake", T["accent_text"],
         f"vLLM 0.35 serves unquantized BF16 at 16k on 6 GiB ({v6['vram_peak']:.2f} GiB) and full 32k on 8 GiB ({v8['vram_peak']:.2f} GiB), parking to {v8['park']['parked_vram_mib']} MiB.",
         f"{data['ratio_4b']:.1f}× faster than 4B · {data['ratio_8b']:.1f}× faster than 8B."),
        ("3 · SGLANG VS. VLLM ON 8 GiB", f"{s8['peak_tps']/1000:.1f}k tok/s peak", T["sglang"],
         f"SGLang 1.0.1 tops batched throughput ({s8['peak_tps']/1000:.1f}k tok/s C8, {s8['vram_peak']:.2f} GiB peak). vLLM uses {s8['vram_peak']-v8['vram_peak']:.2f} GiB less VRAM and adds deep park.",
         "Both fit strict 8 GiB with full 32k MRL."),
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
    fig.text(0.036, 0.036, "Qwen/Qwen3-Embedding-0.6B (1024-d, MRL 32–1024) · Keystone 0.6.0 · llama.cpp a08d6ab · vLLM 0.35.0 · SGLang 1.0.1 · 1× RTX 3090 24 GB", fontsize=9.6, color=T["muted"], ha="left", va="center")
    fig.text(0.964, 0.036, "github.com/shardiolabs/recipes · 2026-12-26", fontsize=10.2, fontweight="bold", color=T["muted"], ha="right", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=T["bg"])
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    d = load_data()
    draw(d, "light", CHARTS / "qwen3-embedding-0.6b-tiers-light.png")
    draw(d, "dark", CHARTS / "qwen3-embedding-0.6b-tiers-dark.png")


if __name__ == "__main__":
    main()
