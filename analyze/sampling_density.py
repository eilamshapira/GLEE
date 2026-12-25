"""
Sampling scheme and data density of the LLM-vs-LLM collection.

This computes the TRUE density directly from the played games, per family:
  - counts: games, distinct configurations (game-parameter combos), distinct
    ordered model pairs, distinct models;
  - games per (configuration x model-pair) CELL: modal / mean / median / min / max,
    and the coverage of populated cells vs the full config x pair grid;
  - games per configuration (across pairs) and games per pair (across configs);
which shows the real allocation: a fixed budget per played cell on a subset of
cells, not the full 1320 x 169 grid.

Outputs (gitignored under output/): a per-family summary CSV, the per-cell count
distribution, and a README with the narrative + numbers.

Usage:
    python analyze/sampling_density.py                       # llm_vs_llm, all families
    python analyze/sampling_density.py --dataset human_vs_llm
"""
import argparse
import os

import numpy as np
import pandas as pd

# Game-parameter columns that define a "configuration" per family
# (source of truth: ML.py:318 params_per_familiy).
CONFIG_COLS = {
    "persuasion": ["game_args_is_myopic", "game_args_product_price", "game_args_p",
                   "game_args_v", "game_args_is_seller_know_cv", "game_args_is_buyer_know_p",
                   "game_args_seller_message_type", "game_args_allow_buyer_message"],
    "negotiation": ["game_args_complete_information", "game_args_messages_allowed",
                    "game_args_max_rounds", "game_args_seller_value", "game_args_buyer_value",
                    "game_args_product_price_order"],
    "bargaining": ["game_args_complete_information", "game_args_messages_allowed",
                   "game_args_max_rounds", "game_args_delta_1", "game_args_delta_2",
                   "game_args_money_to_divide"],
}
PAIR_COLS = ["player_1_args_model_name", "player_2_args_model_name"]


def describe(series):
    return {"mean": float(series.mean()), "median": float(series.median()),
            "min": int(series.min()), "max": int(series.max())}


def analyze_family(family, path):
    df = pd.read_csv(path)
    cfg_cols = [c for c in CONFIG_COLS[family] if c in df.columns]
    pair_cols = [c for c in PAIR_COLS if c in df.columns]
    for c in cfg_cols + pair_cols:
        df[c] = df[c].astype(str)

    n_games = len(df)
    n_configs = df[cfg_cols].drop_duplicates().shape[0]
    n_pairs = df[pair_cols].drop_duplicates().shape[0]
    n_models = len(set(df[pair_cols[0]]) | set(df[pair_cols[1]]))

    per_cell = df.groupby(cfg_cols + pair_cols).size()
    per_config = df.groupby(cfg_cols).size()
    per_pair = df.groupby(pair_cols).size()

    populated_cells = int(per_cell.shape[0])
    grid_cells = n_configs * n_pairs
    modal_cell = int(per_cell.mode().iloc[0])
    modal_share = float((per_cell == modal_cell).mean())

    # H asked how 169 pairs x 1320 configs yields the paper's "2500/2500/1000".
    # Those are games PER MODEL PER ROLE: total games / n_models (each game is one
    # player_1 instance + one player_2 instance, one per model per role on average).
    games_per_model_per_role = n_games / n_models if n_models else np.nan
    p1_counts = df[pair_cols[0]].value_counts()

    row = {
        "family": family, "n_games": n_games, "n_configurations": n_configs,
        "n_model_pairs": n_pairs, "n_models": n_models,
        "games_per_model_per_role": games_per_model_per_role,
        "games_per_model_per_role_min": int(p1_counts.min()),
        "games_per_model_per_role_max": int(p1_counts.max()),
        "populated_cells": populated_cells, "grid_cells": grid_cells,
        "cell_coverage_frac": populated_cells / grid_cells if grid_cells else np.nan,
        "avg_games_per_populated_cell": n_games / populated_cells if populated_cells else np.nan,
        "avg_games_per_grid_cell": n_games / grid_cells if grid_cells else np.nan,
        "modal_games_per_cell": modal_cell, "modal_cell_share": modal_share,
        "games_per_populated_cell_min": int(per_cell.min()),
        "games_per_populated_cell_median": float(per_cell.median()),
        "games_per_populated_cell_max": int(per_cell.max()),
        "games_per_config_mean": describe(per_config)["mean"],
        "games_per_config_median": describe(per_config)["median"],
        "games_per_config_min": describe(per_config)["min"],
        "games_per_config_max": describe(per_config)["max"],
        "games_per_pair_mean": describe(per_pair)["mean"],
        "games_per_pair_median": describe(per_pair)["median"],
        "games_per_pair_min": describe(per_pair)["min"],
        "games_per_pair_max": describe(per_pair)["max"],
    }
    dist = per_cell.value_counts().sort_index().rename_axis("games_in_cell").reset_index(name="n_cells")
    dist.insert(0, "family", family)
    return row, dist


def run(args):
    os.makedirs(args.out, exist_ok=True)
    rows, dists = [], []
    for family in args.families:
        path = os.path.join(args.input_dir, f"{args.dataset}_{family}_with_stats.csv")
        if not os.path.exists(path):
            print(f"[skip] {family}: {path} not found")
            continue
        row, dist = analyze_family(family, path)
        rows.append(row)
        dists.append(dist)
        print(f"[ok] {family}: {row['n_games']} games | {row['n_configurations']} configs x "
              f"{row['n_model_pairs']} pairs | {row['games_per_model_per_role']:.0f} games/model/role "
              f"| populated {row['populated_cells']}/{row['grid_cells']} "
              f"cells ({row['cell_coverage_frac']*100:.1f}%) | modal {row['modal_games_per_cell']} "
              f"games/cell ({row['modal_cell_share']*100:.0f}% of populated)")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, f"{args.dataset}_sampling_density.csv"), index=False)
    if dists:
        pd.concat(dists, ignore_index=True).to_csv(
            os.path.join(args.out, f"{args.dataset}_per_cell_distribution.csv"), index=False)
    write_readme(summary, args)
    print(f"\nDone. Outputs in {args.out}/")
    return summary


def write_readme(summary, args):
    if summary.empty:
        return
    lines = ["# Sampling scheme and data density", "",
             f"Reproduce: `python analyze/sampling_density.py --dataset {args.dataset}`", "",
             "Computed directly from the played games. A *configuration* = a unique "
             "combination of game parameters; a *cell* = one configuration × one ordered "
             "model pair.", "", "## Per-family density", ""]
    hdr = ("| Family | Games | Configs | Pairs | Populated cells (of grid) | "
           "Modal games/cell | Avg games/populated cell | Median games/config | Median games/pair |")
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines += [hdr, sep]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r.family} | {int(r.n_games)} | {int(r.n_configurations)} | {int(r.n_model_pairs)} | "
            f"{int(r.populated_cells)} / {int(r.grid_cells)} ({r.cell_coverage_frac*100:.1f}%) | "
            f"{int(r.modal_games_per_cell)} ({r.modal_cell_share*100:.0f}%) | "
            f"{r.avg_games_per_populated_cell:.1f} | {r.games_per_config_median:.0f} | "
            f"{r.games_per_pair_median:.0f} |")
    lines += ["", "## How to read this", "",
              "- **Games per model per role**: "
              "total games ÷ number of models (13). Bargaining ≈2465, negotiation ≈2435, "
              "persuasion ≈1002 — see the `games_per_model_per_role` column (nearly uniform "
              "across models). So the per-family totals are `games_per_model_per_role × 13`, "
              "distributed across configurations × opponent pairs — NOT a subsample of a "
              "169×1320 grid.",
              "- **Games per pair per configuration:** the *modal games/cell* column is the "
              "per-cell budget actually used (≈1 game per played config×pair cell); the fixed "
              "budget lives at the per-model-per-role level, not per cell.",
              "- **Coverage below one game per cell:** this statistic divides total games by "
              "the FULL configuration×pair grid (`grid_cells`). Only a subset of cells is played "
              "(`populated_cells`, 20–40%), each with ≈1 game — the budget is per model/role, not "
              "per grid cell.",
              "", "Per-cell histogram: `" + f"{args.dataset}_per_cell_distribution.csv" + "`; "
              "summary: `" + f"{args.dataset}_sampling_density.csv" + "`."]
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="sampling scheme & data density")
    ap.add_argument("--families", nargs="+", default=["bargaining", "negotiation", "persuasion"])
    ap.add_argument("--dataset", default="llm_vs_llm", help="llm_vs_llm or human_vs_llm")
    ap.add_argument("--input-dir", default="output/configs", dest="input_dir")
    ap.add_argument("--out", default="output/sampling_density")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
