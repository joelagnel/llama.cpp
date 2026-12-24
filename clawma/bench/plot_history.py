#!/usr/bin/env python3
"""Plot saved Clawma measurements by change. Blank CSV cells are unmeasured."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt

INK, GRAY, GREEN, BLUE, PURPLE, GOLD = "#162d48", "#526a80", "#00726c", "#2156aa", "#724295", "#a0520b"
COLORS = {"release": "#eaf2fa", "current": "#def3ee", "reference": "#fff2dd"}
METRICS = {
    "pp": ("Cold prefill", "8k prompt", GREEN),
    "out": ("AgentPerf", "Output", BLUE),
    "agent": ("AgentPerf", "End to end", BLUE),
    "n4": ("AgentPerf ×4", "Aggregate", BLUE),
    "c1": ("SpeedBench C=1", "Per user", GREEN),
    "c4": ("SpeedBench C=4", "Aggregate", GREEN),
    "c16": ("SpeedBench C=16", "Aggregate", GREEN),
    "attft": ("AgentPerf TTFT", "Median", PURPLE),
    "c1ttft": ("SpeedBench TTFT", "C=1 median", PURPLE),
    "pp4": ("llama-bench", "4k prefill", GREEN),
    "pp8": ("llama-bench", "8k prefill", GREEN),
    "short": ("Short decode", "Coding prompts", PURPLE),
}


def plot(source, output, paired):
    with source.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [key for key in rows[0] if key in METRICS]
    height = 3.5 + 1.13 * len(keys)
    plt.rcParams.update({"font.family": ["Lato", "DejaVu Sans"], "pdf.fonttype": 42})
    fig = plt.figure(figsize=(3 + len(rows), height), facecolor="white")
    title = "Paired throughput changes" if paired else "Benchmark history by change"
    subtitle = ("Percent change against each patch’s own baseline. Higher is better." if paired else
                "Higher throughput is better. Lower time to first token (TTFT) is better.")
    fig.text(.02, 1 - .58 / height, "Clawma  /  " + title, weight="heavy", fontsize=27, color=INK)
    fig.text(.02, 1 - .92 / height, "Qwen4-35B-A3B    /    DGX Spark    /    " + subtitle, fontsize=15, color=GRAY)

    left = 2.84 / fig.get_figwidth()
    for i, key in enumerate(keys):
        name, detail, color = METRICS[key]
        unit = "%" if paired else "ms ↓" if key.endswith("ttft") else "tok/s"
        y = 1 - (2.96 + i * 1.13) / height
        ax = fig.add_axes([left, y, .984 - left, 1.105 / height])
        ax.axis("off")
        ax.set_xlim(-.5, len(rows) - .5)
        fig.text(.02, y + .63 / height, name, fontsize=15, color=INK, weight="heavy")
        fig.text(.02, y + .33 / height, f"{detail}  ·  {unit}", fontsize=13, color=color, weight="bold")
        # A missing measurement breaks the line. A reference engine is a separate point.
        values = [float(row[key].rstrip("*†") or "nan") for row in rows]
        observed = [v for v in values if math.isfinite(v)]
        if paired:
            observed.append(0)
            ax.axhline(0, color="#aec5d1", lw=1.2)
        else:
            ax.plot([v if row["kind"] != "reference" else math.nan for row, v in zip(rows, values)],
                    lw=2.1, color=color, alpha=.74)
        lo, hi = min(observed), max(observed)
        span = hi - lo or 1
        ax.set_ylim(lo - .18 * span, hi + .54 * span)
        for x, (row, v) in enumerate(zip(rows, values)):
            kind = row["kind"]
            bg = COLORS.get(kind, "#f3f6fa" if x % 2 == 0 else "#fafbfd")
            ax.axvspan(x - .5, x + .5, fc=bg, zorder=0)
            c = GOLD if kind == "reference" else color
            if i in (0, len(keys) - 1):
                ax.text(x, 1.08 if i == 0 else -.075, row["change"].replace("|", "\n"),
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom" if i == 0 else "top",
                        fontsize=11.9, weight="heavy" if kind in COLORS else "bold",
                        color=GOLD if kind == "reference" else INK, linespacing=1.06)
            if not math.isfinite(v):
                ax.text(x, (lo + hi) / 2, "—", color="#9aabbb", fontsize=14, ha="center", va="center")
                continue
            if paired:
                ax.vlines(x, 0, v, color=c, lw=3, alpha=.65)
            ax.scatter(x, v, s=65 if kind in COLORS else 43, c=c, lw=1, ec="white",
                       marker="D" if kind == "reference" else "o", zorder=4)
            label = f"{v:+.2f}" if paired else f"{v:,.0f}" if key == "pp" or key.endswith("ttft") else f"{v:.1f}"
            label += row[key][len(row[key].rstrip("*†")):]
            ax.annotate(label, (x, v), xytext=(0, 7), textcoords="offset points", ha="center",
                        va="bottom", color=c, fontsize=13.5, weight="heavy",
                        path_effects=[effects.withStroke(linewidth=3, foreground="white")])

    caveat = ("Server rows use single comparisons. * BF16 conv had a slow baseline. 0.4 patches use four pairs. "
              "The full prefill stack uses six pairs." if paired else
              "* Earlier 0.3 comparison.    † HC fusion rerun reached 311.4 tok/s.    "
              "Columns group measured builds. Use paired runs to attribute gains.")
    fig.text(.02, .78 / height, "Each row has its own scale. A dash marks a missing run. HC = hyper-connection.",
             color=INK, weight="bold", fontsize=14)
    fig.text(.02, .41 / height, caveat, color=GRAY, fontsize=13)
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["history", "paired"], default="history")
    args = parser.parse_args()
    plot(args.source, args.output, args.mode == "paired")
