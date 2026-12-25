"""Pair heatmaps (paper Figures 1--6) over BOTH collection phases.

Replaces the LaTeX \\cellcolor tables of the original submission with
matplotlib figures covering all 24 LLM agents (9 Phase-1-only models,
4 anchors present in both phases, 11 Phase-2-only reasoning arms).
Ordered pairs that were never sampled (structurally: Phase-1-only vs
Phase-2-only) are drawn WHITE with an 'x'.

Cell value = mean of the metric over all games of that ordered
(Alice, Bob) pair, pooling the two phases where a pair appears in both
(the anchor block). Metrics come from the same loaders as the paper's
regressions (interactions_ci.load_family -> efficiency / fairness /
alice_self_gain / bob_self_gain, canonical model names).

Usage:
    python analyze/pair_heatmaps.py [--copy-to DIR]

Outputs: output/paper_figures/{family}_{self_gain|outcome}.{pdf,png}
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interactions_ci import load_family  # noqa: E402

# ---- publication style (house block, cf. equilibrium_report.py) -------------
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.dpi": 120,
})

# Agent order: Phase-1-only block, anchor block (both phases), Phase-2-only block.
P1_ONLY = [
    "claude-3-5-sonnet-v2@20241022", "claude-3-7-sonnet@20250219",
    "gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash",
    "gemini-2.0-flash-lite", "grok-2-1212",
    "llama-3.1-405b-instruct-maas", "mistral-large-2411",
]
ANCHORS = ["gpt-4o", "gpt-4o-mini", "o3-mini", "llama-33-70b"]
P2_ONLY = [
    "g25-flash-lite", "g25-flash-t0", "g25-flash-t512", "g25-flash-default",
    "g35-flash-t0", "g35-flash-low", "g35-flash-high",
    "g31-pro-low", "g31-pro-high", "gpt-54-mini", "gpt-54-nano",
]
AGENTS = P1_ONLY + ANCHORS + P2_ONLY
BLOCK_EDGES = [len(P1_ONLY), len(P1_ONLY) + len(ANCHORS)]  # separator positions
# Single-letter axis labels (A..X); the letter->model key goes in the figure caption.
LETTERS = [chr(ord("A") + i) for i in range(len(AGENTS))]

DISPLAY = {
    "claude-3-5-sonnet-v2@20241022": "Claude-3.5-Sonnet",
    "claude-3-7-sonnet@20250219": "Claude-3.7-Sonnet",
    "gemini-1.5-flash": "Gemini-1.5-Flash", "gemini-1.5-pro": "Gemini-1.5-Pro",
    "gemini-2.0-flash": "Gemini-2.0-Flash", "gemini-2.0-flash-lite": "Gemini-2.0-Flash-Lite",
    "grok-2-1212": "Grok-2", "llama-3.1-405b-instruct-maas": "Llama-3.1-405B",
    "mistral-large-2411": "Mistral-Large",
    "gpt-4o": "GPT-4o", "gpt-4o-mini": "GPT-4o-mini", "o3-mini": "o3-mini",
    "llama-33-70b": "Llama-3.3-70B",
    "g25-flash-t0": "Gemini-2.5-Flash (think 0)", "g25-flash-t512": "Gemini-2.5-Flash (think 512)",
    "g25-flash-default": "Gemini-2.5-Flash (think dyn.)", "g25-flash-lite": "Gemini-2.5-Flash-Lite",
    "g35-flash-t0": "Gemini-3.5-Flash (think 0)", "g35-flash-low": "Gemini-3.5-Flash (low)",
    "g35-flash-high": "Gemini-3.5-Flash (high)",
    "g31-pro-low": "Gemini-3.1-Pro (low)", "g31-pro-high": "Gemini-3.1-Pro (high)",
    "gpt-54-mini": "GPT-5.4-mini", "gpt-54-nano": "GPT-5.4-nano",
}

FAMILIES = ("bargaining", "negotiation", "persuasion")
PANELS = {
    "self_gain": [("alice_self_gain", "(a) Alice's self-gain"),
                  ("bob_self_gain", "(b) Bob's self-gain")],
    "outcome": [("efficiency", "(a) Efficiency"),
                ("fairness", "(b) Fairness")],
}
P1_COL, P2_COL = "player_1_args_model_name", "player_2_args_model_name"

# classic-corpus canonical names that differ from the unified agent ids
ALIASES = {
    "meta/llama-3.3-70b-instruct-maas": "llama-33-70b",
    "meta/llama-3.1-405b-instruct-maas": "llama-3.1-405b-instruct-maas",
}


def load_pooled(fam: str) -> pd.DataFrame:
    parts = []
    for path in (f"output/configs/llm_vs_llm_{fam}_with_stats.csv",
                 f"output/configs/llm_vs_llm_v2_{fam}_with_stats.csv"):
        d = load_family(fam, path)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    for col in (P1_COL, P2_COL):
        d[col] = d[col].replace(ALIASES)
    unmapped = set(d[P1_COL]).union(d[P2_COL]) - set(AGENTS)
    assert not unmapped, f"unmapped model names: {sorted(unmapped)}"
    return d[d[P1_COL].isin(AGENTS) & d[P2_COL].isin(AGENTS)]


def pair_matrix(d: pd.DataFrame, metric: str):
    # count (not size): n is the number of games where this metric is defined
    g = d.groupby([P1_COL, P2_COL])[metric].agg(["mean", "count"])
    mean = g["mean"].unstack().reindex(index=AGENTS, columns=AGENTS)
    n = g["count"].unstack().reindex(index=AGENTS, columns=AGENTS).fillna(0)
    return mean.to_numpy(dtype=float), n.to_numpy()


def draw_panel(ax, M, n, title):
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("white")
    A = np.ma.masked_invalid(M)
    im = ax.imshow(A, cmap=cmap, aspect="equal")
    # unplayed pairs: white cell with a small gray x
    ys, xs = np.where(n == 0)
    ax.scatter(xs, ys, marker="x", s=8, c="#a8a8a8", linewidths=0.7)
    # phase-block separators
    for e in BLOCK_EDGES:
        ax.axhline(e - 0.5, color="#444444", lw=0.7)
        ax.axvline(e - 0.5, color="#444444", lw=0.7)
    ax.set_xticks(range(len(AGENTS)), LETTERS, fontsize=8)
    ax.set_yticks(range(len(AGENTS)), LETTERS, fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Bob", fontsize=8)
    ax.set_ylabel("Alice", fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_visible(False)
    return im


def add_letter_key(fig):
    """Three-column letter -> model key under the panels, above the caption."""
    ncol, nrow = 3, 8
    x0, x1 = 0.06, 0.98
    y0, y1 = 0.205, 0.025
    for i, (letter, agent) in enumerate(zip(LETTERS, AGENTS)):
        col, row = i // nrow, i % nrow
        x = x0 + col * (x1 - x0) / ncol
        yy = y0 - row * (y0 - y1) / (nrow - 1)
        fig.text(x, yy, f"{letter}", fontsize=8.5, fontweight="bold",
                 color="#3b4048", ha="left", va="center")
        fig.text(x + 0.018, yy, DISPLAY[agent], fontsize=8.5,
                 color="#3b4048", ha="left", va="center")


def make_figure(fam: str, kind: str, d: pd.DataFrame, outdir: str):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.5))
    for ax, (metric, title) in zip(axes, PANELS[kind]):
        M, n = pair_matrix(d, metric)
        draw_panel(ax, M, n, title)
    fig.tight_layout(rect=(0, 0.235, 1, 1))
    add_letter_key(fig)
    base = os.path.join(outdir, f"{fam}_{kind}")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", base + ".{pdf,png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-to", default=None,
                    help="also copy the PDFs/PNGs to this directory (e.g. the paper repo)")
    args = ap.parse_args()

    outdir = "output/paper_figures"
    os.makedirs(outdir, exist_ok=True)
    for fam in FAMILIES:
        d = load_pooled(fam)
        n_pairs = d.groupby([P1_COL, P2_COL]).size()
        print(f"{fam}: {len(d)} games, {len(n_pairs)} ordered pairs populated "
              f"of {len(AGENTS) ** 2}")
        for kind in PANELS:
            make_figure(fam, kind, d, outdir)

    print("LaTeX letter key:")
    key = ", ".join(f"{l}: {DISPLAY[a]}" for l, a in zip(LETTERS, AGENTS))
    print(key)

    if args.copy_to:
        os.makedirs(args.copy_to, exist_ok=True)
        for f in os.listdir(outdir):
            shutil.copy2(os.path.join(outdir, f), args.copy_to)
        print("copied all figures to", args.copy_to)


if __name__ == "__main__":
    main()
