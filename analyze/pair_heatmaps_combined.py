"""Combined 2x2 pair heatmaps (paper figures figures/pair_heatmaps/{family}_combined.pdf).

Panels: (a) Alice's self-gain, (b) Bob's self-gain, (c) efficiency, (d) fairness, each the
mean over all games of the ordered (Alice, Bob) pair, pooling Phase 1 and Phase 2 (same data,
agent order, colors and letter key as analyze/pair_heatmaps.py, which draws the panels as two
separate 1x2 figures). Also writes the four underlying matrices (means and game counts) as CSV
so that each panel can be checked against its data.

Usage: python analyze/pair_heatmaps_combined.py [--families bargaining negotiation persuasion]
Outputs: output/paper_figures/{family}_combined.{pdf,png}
         output/paper_figures/{family}_combined_{metric}_{mean|n}.csv
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_heatmaps import (AGENTS, DISPLAY, LETTERS, draw_panel, load_pooled,  # noqa: E402
                           pair_matrix)

PANELS = [("alice_self_gain", "(a) Alice's self-gain"), ("bob_self_gain", "(b) Bob's self-gain"),
          ("efficiency", "(c) Efficiency"), ("fairness", "(d) Fairness")]


def add_letter_key(fig, y0=0.105, y1=0.012):
    ncol, nrow = 3, 8
    x0, x1 = 0.06, 0.98
    for i, (letter, agent) in enumerate(zip(LETTERS, AGENTS)):
        col, row = i // nrow, i % nrow
        x = x0 + col * (x1 - x0) / ncol
        yy = y0 - row * (y0 - y1) / (nrow - 1)
        fig.text(x, yy, letter, fontsize=8.5, fontweight="bold", color="#3b4048", ha="left", va="center")
        fig.text(x + 0.018, yy, DISPLAY[agent], fontsize=8.5, color="#3b4048", ha="left", va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["bargaining", "negotiation", "persuasion"])
    args = ap.parse_args()
    outdir = "output/paper_figures"
    os.makedirs(outdir, exist_ok=True)
    for fam in args.families:
        d = load_pooled(fam)
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 10.2))
        for ax, (metric, title) in zip(axes.ravel(), PANELS):
            M, n = pair_matrix(d, metric)
            draw_panel(ax, M, n, title)
            idx = [f"{l} {DISPLAY[a]}" for l, a in zip(LETTERS, AGENTS)]
            pd.DataFrame(M, index=idx, columns=LETTERS).to_csv(f"{outdir}/{fam}_combined_{metric}_mean.csv")
            pd.DataFrame(n, index=idx, columns=LETTERS).to_csv(f"{outdir}/{fam}_combined_{metric}_n.csv")
        fig.tight_layout(rect=(0, 0.125, 1, 1))
        add_letter_key(fig)
        base = os.path.join(outdir, f"{fam}_combined")
        fig.savefig(base + ".pdf", bbox_inches="tight")
        fig.savefig(base + ".png", bbox_inches="tight")
        plt.close(fig)
        print("wrote", base + ".{pdf,png}", f"({len(d)} games)")


if __name__ == "__main__":
    main()
