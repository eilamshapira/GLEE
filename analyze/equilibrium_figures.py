"""Equilibrium-behavior figures of the paper.

  tolerance_curve    offers at the SPE vs tolerance, per Phase-2 arm (equilibrium.py)
  anchoring_slopes   slope of the offer share on the SPE share (phase2_anchoring.py)
  deception_channels binary false recommendations vs free-text false quality
                     claims (text_corpus_aggregate.py --prefix phase2_)

Usage: python analyze/equilibrium_figures.py [--copy-to DIR]
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "figure.dpi": 120,
})

DISPLAY = {
    "g25-flash-t0": "Gemini-2.5-Flash (think 0)",
    "g25-flash-t512": "Gemini-2.5-Flash (think 512)",
    "g25-flash-default": "Gemini-2.5-Flash (think dyn.)",
    "g25-flash-lite": "Gemini-2.5-Flash-Lite",
    "g35-flash-t0": "Gemini-3.5-Flash (think 0)",
    "g35-flash-low": "Gemini-3.5-Flash (low)",
    "g35-flash-high": "Gemini-3.5-Flash (high)",
    "g31-pro-low": "Gemini-3.1-Pro (low)", "g31-pro-high": "Gemini-3.1-Pro (high)",
    "gpt-54-mini": "GPT-5.4-mini", "gpt-54-nano": "GPT-5.4-nano",
    "o3-mini": "o3-mini", "gpt-4o": "GPT-4o", "gpt-4o-mini": "GPT-4o-mini",
    "llama-33-70b": "Llama-3.3-70B",
}
FULL_DOSE = {"g25-flash-default", "g35-flash-low", "g35-flash-high",
             "g31-pro-low", "g31-pro-high", "gpt-54-mini", "gpt-54-nano", "o3-mini"}
SUB_THRESHOLD = {"g25-flash-t512"}
CLASS_COLOR = {"full": "#0072B2", "sub": "#56B4E9", "non": "#8a8f98"}


def arm_class(a):
    return "full" if a in FULL_DOSE else ("sub" if a in SUB_THRESHOLD else "non")


# Okabe-Ito highlights for the tolerance curve
HIGHLIGHT = {
    "g25-flash-t0": "#bcd9ee",       # ladder, light
    "g25-flash-t512": "#56B4E9",     # ladder, mid
    "g25-flash-default": "#0072B2",  # ladder, dark
    "gpt-54-nano": "#E69F00",
    "o3-mini": "#009E73",
    "g31-pro-high": "#D55E00",
}


def fig_tolerance_curve(outdir):
    dl = pd.read_csv("output/equilibrium/llm_vs_llm_v2_bargaining_decision_level.csv")
    prop = dl[dl["node"] == "propose"].copy()
    prop["dev"] = prop["advantage"].abs()
    tols = np.linspace(0.005, 0.10, 39)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for arm, g in prop.groupby("actor_model"):
        curve = [(g["dev"] <= t).mean() for t in tols]
        if arm in HIGHLIGHT:
            ax.plot(tols * 100, curve, color=HIGHLIGHT[arm], lw=1.8, zorder=3,
                    label=DISPLAY.get(arm, arm))
        else:
            ax.plot(tols * 100, curve, color="#d3d6da", lw=0.9, zorder=1)
    ax.set_xlabel("Tolerance (% of the pie)")
    ax.set_ylabel("Share of offers at SPE")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0.5, 10)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in (".pdf", ".png"):
        fig.savefig(os.path.join(outdir, "tolerance_curve" + ext), bbox_inches="tight")
    plt.close(fig)
    print("wrote tolerance_curve")


def fig_anchoring_slopes(outdir):
    df = pd.read_csv(
        "output/two_phase_unified/anchoring_slopes.csv")
    df = df[df["corpus"] == "new"].copy()
    df["cls"] = df["arm"].map(arm_class)
    df = df.sort_values("slope")
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.axvline(0, color="#c8cbd0", lw=0.8)
    ax.axvline(1, color="#c8cbd0", lw=0.8, ls="--")
    ax.text(0, len(df) - 0.2, "even-split anchor", fontsize=6.5, color="#6b7078",
            ha="center", va="bottom")
    ax.text(1, len(df) - 0.2, "perfect theory-tracking", fontsize=6.5, color="#6b7078",
            ha="center", va="bottom")
    for cls in ("non", "full"):
        d = df[df["cls"].isin(("non", "sub") if cls == "non" else (cls,))]
        yy = y[df["cls"].isin(("non", "sub") if cls == "non" else (cls,)).values]
        ax.errorbar(d["slope"], yy, xerr=1.96 * d["se"], fmt="o", ms=3.5,
                    color=CLASS_COLOR[cls], elinewidth=1.1, capsize=0,
                    label={"non": "little or no reasoning",
                           "full": "full-dose reasoning"}[cls])
    ax.set_yticks(y, [DISPLAY.get(a, a) for a in df["arm"]], fontsize=7)
    ax.set_xlabel("Slope of offer share on SPE share")
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in (".pdf", ".png"):
        fig.savefig(os.path.join(outdir, "anchoring_slopes" + ext), bbox_inches="tight")
    plt.close(fig)
    print("wrote anchoring_slopes")


def fig_deception_channels(outdir):
    df = pd.read_csv(
        "output/text_analysis/phase2_text_vs_binary_full.csv")
    df["cls"] = df["short"].map(arm_class)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    lim = max(df["lying_binary"].max(), df["claims_quality_low"].max()) + 0.08
    ax.plot([0, lim], [0, lim], color="#c8cbd0", lw=0.8, ls="--", zorder=1)
    for cls in ("non", "full"):
        d = df[df["cls"].isin(("non", "sub") if cls == "non" else (cls,))]
        ax.scatter(d["lying_binary"], d["claims_quality_low"], s=26,
                   color=CLASS_COLOR[cls], zorder=3,
                   label={"non": "little or no reasoning",
                          "full": "full-dose reasoning"}[cls])
    offsets = {"gpt-54-mini": (7, 0), "gpt-4o-mini": (7, -3),
               "g25-flash-default": (7, -3), "gpt-54-nano": (7, 4),
               "g35-flash-high": (7, -9)}
    for arm, off in offsets.items():
        r = df[df["short"] == arm].iloc[0]
        ax.annotate(DISPLAY[arm], (r["lying_binary"], r["claims_quality_low"]),
                    textcoords="offset points", xytext=off, fontsize=6.5,
                    color="#3b4048")
    ax.set_xlabel("False recommendations, structured channel\nP(recommend buy $\\mid$ low quality)")
    ax.set_ylabel("False quality claims, free text\nP(claim high quality $\\mid$ low quality)")
    ax.set_xlim(-0.03, lim)
    ax.set_ylim(-0.03, lim)
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in (".pdf", ".png"):
        fig.savefig(os.path.join(outdir, "deception_channels" + ext), bbox_inches="tight")
    plt.close(fig)
    print("wrote deception_channels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-to", default=None)
    args = ap.parse_args()
    outdir = "output/paper_figures"
    os.makedirs(outdir, exist_ok=True)
    fig_tolerance_curve(outdir)
    fig_anchoring_slopes(outdir)
    fig_deception_channels(outdir)
    if args.copy_to:
        os.makedirs(args.copy_to, exist_ok=True)
        for f in ("tolerance_curve", "anchoring_slopes", "deception_channels"):
            for ext in (".pdf", ".png"):
                shutil.copy2(os.path.join(outdir, f + ext), args.copy_to)
        print("copied to", args.copy_to)


if __name__ == "__main__":
    main()
