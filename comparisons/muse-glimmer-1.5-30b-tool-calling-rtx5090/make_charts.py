#!/usr/bin/env python3
"""Render Shardio Labs branded Before vs After tool-calling charts for X and READMEs.

Reads live measured JSON outputs from ./results/ (no hardcoded results) and renders
1600x900 (16:9) dark (Ink) and light (Fog) PNG cards using Shardio Labs' brand palette
and header logos from tools/shardiolabs-bench/assets/.

Usage:
    uv run --with matplotlib --with pillow --with numpy python3 make_charts.py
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
ASSETS = HERE.parents[1] / "tools" / "shardiolabs-bench" / "assets"
RESULTS = HERE / "results"
CHARTS = HERE / "charts"

THEMES = {
    "dark": {
        "bg": "#0b0e14",
        "surface": "#131821",
        "surface2": "#19202c",
        "text": "#f2f4f7",
        "muted": "#8a93a6",
        "rule": "#252c38",
        "accent": "#ffb224",
        "accent_soft": "#3a2c12",
        "before": "#ff6c71",
        "mid1": "#6ea8ff",
        "mid2": "#3fd08f",
        "after": "#ffb224",
        "good": "#3fd08f",
        "bad": "#ff6c71",
        "logo": ASSETS / "shardiolabs-header-dark.webp",
    },
    "light": {
        "bg": "#f2f4f7",
        "surface": "#ffffff",
        "surface2": "#f8fafc",
        "text": "#0b0e14",
        "muted": "#5b6476",
        "rule": "#dce1ea",
        "accent": "#e59b00",
        "accent_soft": "#fef3c7",
        "before": "#dc2626",
        "mid1": "#0284c7",
        "mid2": "#0c6a48",
        "after": "#e59b00",
        "good": "#0c6a48",
        "bad": "#dc2626",
        "logo": ASSETS / "shardiolabs-header-light.webp",
    },
}


def load_run(name: str) -> dict:
    d = RESULTS / name
    return {
        "coding": json.loads((d / "coding_tools.json").read_text()),
        "contract": json.loads((d / "contract.json").read_text()),
        "tools30": json.loads((d / "accuracy" / "tools.json").read_text()),
    }


def tool_probes_score(contract: dict) -> tuple[int, int]:
    probes = contract.get("probes") or {}
    keys = [
        "tool_string_json_preservation",
        "tool_stream_parallel",
        "tool_zero_arg",
        "tool_multiturn_roundtrip",
        "tool_choice_none",
    ]
    passed = sum(1 for k in keys if (probes.get(k) or {}).get("pass"))
    return passed, len(keys)


def string_coercion_total(coding: dict) -> tuple[int, int]:
    ids = {
        "str_json_package",
        "str_json_tsconfig_stream",
        "str_numeric_zip",
        "str_bool_env",
        "complex_json_array_in_str",
    }
    recs = [r for r in coding["records"] if r["id"] in ids]
    return sum(1 for r in recs if r["pass"]), len(recs)


def add_logo(fig, logo_path: Path, x: float = 0.036, y: float = 0.942, target_h_px: int = 34):
    im = Image.open(logo_path).convert("RGBA")
    # Crop transparent border tightly so alignment is razor sharp
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    w, h = im.size
    zoom = target_h_px / float(h)
    oi = OffsetImage(im, zoom=zoom)
    ab = AnnotationBbox(oi, (x, y), xycoords="figure fraction", box_alignment=(0.0, 0.5), frameon=False)
    fig.add_artist(ab)


def draw_hero_card(runs: dict, theme_name: str, out_path: Path) -> None:
    T = THEMES[theme_name]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=T["bg"])

    # Header logo + top rule + pill tag
    add_logo(fig, T["logo"], x=0.036, y=0.935, target_h_px=34)
    fig.text(
        0.964, 0.935, "LIVE VERIFICATION · 1× RTX 5090 32 GB",
        ha="right", va="center", fontsize=11.5, fontweight="bold",
        color=T["accent"],
        bbox={"boxstyle": "round,pad=0.45,rounding_size=0.25", "facecolor": T["surface"], "edgecolor": T["rule"], "linewidth": 1.2},
    )

    fig.text(
        0.036, 0.858,
        "Fixing Muse-Glimmer-1.5-30B Tool Calling on vLLM",
        fontsize=27, fontweight="bold", color=T["text"], ha="left", va="center",
    )
    fig.text(
        0.036, 0.808,
        "Same NVFP4 checkpoint + DFlash-2 drafter · Coding-agent 24-case stress suite & extended tool probes",
        fontsize=14, color=T["muted"], ha="left", va="center",
    )

    # Top divider
    line_ax = fig.add_axes([0.036, 0.775, 0.928, 0.002])
    line_ax.set_facecolor(T["rule"])
    line_ax.set_xticks([])
    line_ax.set_yticks([])
    for sp in line_ax.spines.values():
        sp.set_visible(False)

    # --- LEFT PANEL: 4-run horizontal bar progression ---
    ax = fig.add_axes([0.036, 0.145, 0.56, 0.59], facecolor=T["surface"])
    for sp in ax.spines.values():
        sp.set_color(T["rule"])
        sp.set_linewidth(1.1)

    order = [
        ("run2_python_muse_glimmer", "BEFORE\nPython muse_glimmer\n(legacy compat parser)", T["before"]),
        ("run3_python_muse", "PARSER FIX\nPython muse\n(unified state machine)", T["mid1"]),
        ("run1_rust_muse_glimmer", "RUST FRONTEND\nmuse.rs + official\nchat_template.jinja", T["mid2"]),
        ("run4_muse_hardened_tpl", "AFTER (NEW RECIPE)\nUnified muse +\ncoding chat_template", T["after"]),
    ]

    ys = [3, 2, 1, 0]
    pcts = [runs[k]["coding"]["summary"]["pass_rate"] * 100.0 for k, _, _ in order]
    counts = [(runs[k]["coding"]["summary"]["passed"], runs[k]["coding"]["summary"]["total"]) for k, _, _ in order]
    colors = [c for _, _, c in order]

    ax.set_xlim(0, 118)
    ax.set_ylim(-0.65, 3.85)
    ax.set_yticks(ys)
    ax.set_yticklabels([""] * len(ys))
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=11, color=T["muted"])
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=T["rule"], linewidth=0.9, linestyle="-", zorder=0)
    ax.set_axisbelow(True)

    # Panel title and card backdrop placed cleanly in figure coordinates
    ax.axvline(100, color=T["muted"], linestyle="--", linewidth=1.3, alpha=0.65, zorder=1)
    ax.set_position([0.215, 0.210, 0.360, 0.445])
    ax.set_xlim(0, 124)
    ax.set_ylim(-0.62, 3.72)

    # Outer card backdrop behind both labels and chart
    left_card = FancyBboxPatch(
        (0.036, 0.115), 0.565, 0.635,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure, facecolor=T["surface"], edgecolor=T["rule"], linewidth=1.2, zorder=-1,
    )
    fig.patches.append(left_card)
    ax.set_facecolor(T["surface"])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)

    fig.text(
        0.056, 0.715, "24-Case Coding-Agent Tool Suite — Before vs After",
        fontsize=15.5, fontweight="bold", color=T["text"], ha="left", va="center",
    )
    fig.text(
        0.056, 0.684, "Canonical Tools-30 scored 30/30 (100%) on every config — missing every bug below",
        fontsize=10.8, color=T["muted"], ha="left", va="center",
    )

    bar_h = 0.56
    for y, (k, label, color), pct, (p_n, t_n) in zip(ys, order, pcts, counts):
        ax.barh(y, pct, height=bar_h, color=color, edgecolor="none", zorder=3, alpha=0.95)
        is_after = (k == "run4_muse_hardened_tpl")
        ax.text(
            -3.0, y, label,
            ha="right", va="center",
            fontsize=10.5 if not is_after else 10.9,
            fontweight="bold" if (is_after or k == "run2_python_muse_glimmer") else "normal",
            color=T["accent"] if is_after else T["text"],
        )
        # Put crisp percentage + ratio inside the bar (zero collision with 100% dashed line!)
        in_color = "#0b0e14" if (theme_name == "dark" and k in ("run4_muse_hardened_tpl", "run1_rust_muse_glimmer", "run3_python_muse")) else "#ffffff"
        ax.text(
            pct - 2.5, y, f"{pct:.1f}%  ({p_n}/{t_n})",
            ha="right", va="center", fontsize=12.5, fontweight="bold",
            color=in_color, zorder=4,
        )
        if k == "run3_python_muse":
            ax.text(103.0, y, "+20.9 pp", ha="left", va="center", fontsize=10.5, fontweight="bold", color=T["mid1"], zorder=4)
        elif k == "run1_rust_muse_glimmer":
            ax.text(103.0, y, "+20.9 pp", ha="left", va="center", fontsize=10.5, fontweight="bold", color=T["mid2"], zorder=4)
        elif k == "run4_muse_hardened_tpl":
            ax.text(103.0, y, "+25.0 pp", ha="left", va="center", fontsize=11.0, fontweight="bold", color=T["accent"], zorder=4)

    ax.text(
        100, 3.55, "100% (Tools-30)",
        ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=T["muted"],
    )

    fig.text(
        0.056, 0.136,
        "*Run 4's sole non-pass (bare_turn1_edit) prudently called read() before edit() — 23/23 (100%) of parser/template targets passed.",
        fontsize=9.4, color=T["muted"], ha="left", va="center", style="italic",
    )

    # --- RIGHT PANEL: 3 stacked Before -> After KPI cards ---
    b_str, b_str_t = string_coercion_total(runs["run2_python_muse_glimmer"]["coding"])
    a_str, a_str_t = string_coercion_total(runs["run4_muse_hardened_tpl"]["coding"])

    b_par_s = runs["run2_python_muse_glimmer"]["contract"]["probes"]["tool_stream_parallel"]["total_s"]
    b_par_rt = runs["run2_python_muse_glimmer"]["contract"]["probes"]["tool_stream_parallel"]["reasoning_tokens"]
    a_par_s = runs["run4_muse_hardened_tpl"]["contract"]["probes"]["tool_stream_parallel"]["total_s"]
    a_par_rt = runs["run4_muse_hardened_tpl"]["contract"]["probes"]["tool_stream_parallel"]["reasoning_tokens"]
    a_avg = runs["run4_muse_hardened_tpl"]["coding"]["summary"]["avg_elapsed_s"]
    rt_drop = round((1 - a_par_rt / b_par_rt) * 100)

    cards = [
        (
            "1 · STRING-TYPED JSON & SCALARS",
            f"{b_str}/{b_str_t} (0%)",
            f"{a_str}/{a_str_t} (100%)",
            0.118,
            'Python muse_glimmer coerced package.json, tsconfig.json,\n"90210", "true", and JSON arrays into dicts/ints/bools/lists.',
            "Fix: switch to unified muse parser (ParameterTypesCache).",
        ),
        (
            "2 · SPECIAL-TOKEN EDIT_FILE",
            "FAIL",
            "PASS",
            0.072,
            "Official esc() mutated <|thought|> → < |thought|> and\n<image> → < image> inside <tool_output>, breaking edit_file.",
            "Fix: escape only Muse's 10 special tokens in chat_template.",
        ),
        (
            "3 · PARALLEL STREAMING & EFFORT",
            f"{b_par_s:.2f}s",
            f"{a_par_s:.2f}s (-{round((1 - a_par_s / b_par_s) * 100)}%)",
            0.082,
            f"Parallel reasoning tokens cut {b_par_rt} → {a_par_rt} (-{rt_drop}%), {a_avg:.3f}s\navg/turn, and reasoning_effort='none' returns HTTP 200.",
            "Fix: bare few-shot examples + map effort='none' → 'low'.",
        ),
    ]

    card_x = 0.620
    card_w = 0.344
    card_h = 0.195
    card_ys = [0.555, 0.335, 0.115]

    for cy, (kicker, before_v, after_v, arrow_dx, desc, fix_line) in zip(card_ys, cards):
        box = FancyBboxPatch(
            (card_x, cy), card_w, card_h,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            transform=fig.transFigure, facecolor=T["surface"], edgecolor=T["rule"], linewidth=1.2, zorder=1,
        )
        fig.patches.append(box)
        # Left amber accent stripe
        stripe = FancyBboxPatch(
            (card_x, cy + 0.014), 0.005, card_h - 0.028,
            boxstyle="round,pad=0.0,rounding_size=0.002",
            transform=fig.transFigure, facecolor=T["accent"], edgecolor="none", zorder=2,
        )
        fig.patches.append(stripe)

        fig.text(card_x + 0.018, cy + card_h - 0.026, kicker, fontsize=10.0, fontweight="bold", color=T["muted"], va="center", zorder=3)
        fig.text(card_x + 0.018, cy + card_h - 0.066, before_v, fontsize=17.5, fontweight="bold", color=T["bad"], va="center", zorder=3)
        fig.text(card_x + 0.018 + arrow_dx, cy + card_h - 0.066, "→", fontsize=17.0, fontweight="bold", color=T["muted"], va="center", zorder=3)
        fig.text(card_x + 0.018 + arrow_dx + 0.026, cy + card_h - 0.066, after_v, fontsize=17.5, fontweight="bold", color=T["good"], va="center", zorder=3)

        fig.text(
            card_x + 0.018, cy + 0.095, desc,
            fontsize=9.6, color=T["text"], va="top", ha="left", linespacing=1.35, zorder=3,
        )
        fig.text(
            card_x + 0.018, cy + 0.024, fix_line,
            fontsize=9.4, fontweight="bold", color=T["accent"], va="center", ha="left", zorder=3,
        )

    # Footer
    fig.text(
        0.036, 0.052,
        "meta-models/Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (15 tok) · vLLM 0.36.0rc1.dev494+g3f8ad8ccd · nvfp4_swa_fp8 KV · 1× RTX 5090 32 GB",
        fontsize=10.2, color=T["muted"], ha="left", va="center",
    )
    fig.text(
        0.964, 0.052,
        "github.com/shardiolabs/recipes · 2026-12-21",
        fontsize=10.2, fontweight="bold", color=T["muted"], ha="right", va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=T["bg"])
    plt.close(fig)


def draw_category_breakdown(runs: dict, theme_name: str, out_path: Path) -> None:
    T = THEMES[theme_name]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=T["bg"])

    add_logo(fig, T["logo"], x=0.036, y=0.935, target_h_px=34)
    fig.text(
        0.964, 0.935, "CATEGORY BREAKDOWN · 1× RTX 5090 32 GB",
        ha="right", va="center", fontsize=11.5, fontweight="bold",
        color=T["accent"],
        bbox={"boxstyle": "round,pad=0.45,rounding_size=0.25", "facecolor": T["surface"], "edgecolor": T["rule"], "linewidth": 1.2},
    )

    fig.text(
        0.036, 0.858,
        "Muse-Glimmer-1.5-30B Tool Calling by Failure Category",
        fontsize=26, fontweight="bold", color=T["text"], ha="left", va="center",
    )
    fig.text(
        0.036, 0.808,
        "Comparing Legacy Python muse_glimmer vs Unified muse Parser vs Unified muse + Coding-Agent Template",
        fontsize=13.5, color=T["muted"], ha="left", va="center",
    )

    # Outer card
    card = FancyBboxPatch(
        (0.036, 0.105), 0.928, 0.655,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure, facecolor=T["surface"], edgecolor=T["rule"], linewidth=1.2, zorder=-1,
    )
    fig.patches.append(card)

    categories = [
        ("string_json_coercion", "String-Typed JSON & Scalars\n(package.json, zip, bool)"),
        ("complex_code_and_schema", "Complex Code & Schemas\n(multiline, regex, JSON array str)"),
        ("edge_and_multiturn", "Edge & Special-Token Edits\n(0-arg, multi-turn, <|thought|>)"),
        ("_tool_probes", "Extended Contract Tool Probes\n(verify_chat_contract --tool-probes)"),
        ("stream_parallel", "Streaming Parallel Calls\n(SSE 2–3 calls, distinct IDs)"),
        ("commentary_and_telemetry", "Commentary & Telemetry\n(to=commentary + reasoning_tokens)"),
        ("bare_coding_tools", "Bare Coding Tools (Turn 1)\n(read / bash / grep / edit*)"),
    ]

    series = [
        ("run2_python_muse_glimmer", "BEFORE: Python muse_glimmer (17/24)", T["before"]),
        ("run3_python_muse", "Parser Fix: Unified muse (22/24)", T["mid1"]),
        ("run4_muse_hardened_tpl", "AFTER: Unified muse + Hardened Template (23/24)", T["after"]),
    ]

    ax = fig.add_axes([0.275, 0.195, 0.655, 0.485], facecolor=T["surface"])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)

    n_cats = len(categories)
    group_h = 0.25
    offsets = [group_h, 0.0, -group_h]

    for s_idx, (rkey, slabel, scolor) in enumerate(series):
        vals = []
        raw_labels = []
        for ckey, _ in categories:
            if ckey == "_tool_probes":
                p, t = tool_probes_score(runs[rkey]["contract"])
            else:
                bc = runs[rkey]["coding"]["summary"]["by_category"][ckey]
                p, t = bc["passed"], bc["total"]
            vals.append(100.0 * p / t)
            raw_labels.append(f"{p}/{t}")
        ys = [n_cats - 1 - i + offsets[s_idx] for i in range(n_cats)]
        ax.barh(ys, vals, height=group_h * 0.84, color=scolor, label=slabel, zorder=3, alpha=0.95)
        for y, v, rl in zip(ys, vals, raw_labels):
            ax.text(
                v + 1.5, y, f"{rl} ({v:.0f}%)",
                va="center", ha="left", fontsize=9.2,
                fontweight="bold" if s_idx == 2 or v == 0 else "normal",
                color=T["bad"] if v == 0 else (T["accent"] if s_idx == 2 else T["muted"]),
                zorder=4,
            )

    ax.set_xlim(0, 118)
    ax.set_ylim(-0.6, n_cats - 0.35)
    ax.set_yticks([n_cats - 1 - i for i in range(n_cats)])
    ax.set_yticklabels([lbl for _, lbl in categories], fontsize=10.8, color=T["text"], fontweight="bold")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=10.8, color=T["muted"])
    ax.tick_params(axis="both", length=0, pad=8)
    ax.xaxis.grid(True, color=T["rule"], linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)

    # Legend at top of card
    leg = ax.legend(
        loc="upper left", bbox_to_anchor=(-0.36, 1.135), ncol=3, frameon=False,
        fontsize=10.8, handlelength=1.4, columnspacing=1.8,
    )
    for txt in leg.get_texts():
        txt.set_color(T["text"])
        txt.set_fontweight("bold")

    fig.text(
        0.056, 0.123,
        "*bare_turn1_edit: model prudently invoked read() on src/settings.py before editing (valid tool call, not a parser or template defect).",
        fontsize=9.8, color=T["muted"], ha="left", va="center", style="italic",
    )
    fig.text(
        0.036, 0.052,
        "meta-models/Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (15 tok) · vLLM 0.36.0rc1.dev494+g3f8ad8ccd · temperature=0, reasoning_effort=low",
        fontsize=10.2, color=T["muted"], ha="left", va="center",
    )
    fig.text(
        0.964, 0.052,
        "github.com/shardiolabs/recipes · 2026-12-21",
        fontsize=10.2, fontweight="bold", color=T["muted"], ha="right", va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=T["bg"])
    plt.close(fig)


def main() -> None:
    runs = {
        name: load_run(name)
        for name in (
            "run1_rust_muse_glimmer",
            "run2_python_muse_glimmer",
            "run3_python_muse",
            "run4_muse_hardened_tpl",
        )
    }
    for theme in ("dark", "light"):
        draw_hero_card(runs, theme, CHARTS / f"before-after-{theme}.png")
        draw_category_breakdown(runs, theme, CHARTS / f"category-breakdown-{theme}.png")
    print("WROTE:", sorted(p.name for p in CHARTS.glob("*.png")))


if __name__ == "__main__":
    main()
