"""Per-game table for the human anchoring analysis (Section 4.5).

One row per human bargaining game of both cohorts: the human's role, the opening
offers, the final split and the configuration. ``human_behavior.py`` uses it for
the correlation between Alice's opening claim and her final share, with and
without games that end in round 1 (where the two are equal by construction).

Shares are nominal (gain / money_to_divide); no agreement counts as 0.

Usage:  python analyze/human_anchoring.py
Output: output/human_anchoring/game_level.csv
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

CONFIG_DIR = "output/configs"
DATA_ROOT = "Data"
OUT = "output/human_anchoring"

# (label, with_stats csv stem, Data/ folder)
COHORTS = [("classic", "human_vs_llm_bargaining", "human_vs_llm"),
           ("phase2", "human_vs_llm_v2_bargaining", "human_vs_llm_v2")]

# Columns that define a configuration cell (the cluster id).
CFG_COLS = ["game_args_complete_information", "game_args_messages_allowed",
            "game_args_max_rounds", "game_args_delta_1", "game_args_delta_2",
            "game_args_money_to_divide"]


def game_dir(game_id: str, data_root: str, subset: str, uid: str | None) -> str:
    """Raw game directory (3-level hash fanout); mirrors equilibrium.game_dir_from_id."""
    parts = [data_root, subset] + ([uid] if uid else [])
    parts += ["bargaining", game_id[0], game_id[1], game_id[2], game_id]
    return os.path.join(*parts)


def _first_offers(path: str) -> dict:
    """Alice's and Bob's first offers from one raw game.csv.

    Returns nominal money amounts. An offer row is one with both gains filled in;
    a decision row has `decision` filled instead. Alice proposes in odd rounds.
    """
    if not os.path.exists(path):
        return {}
    try:
        g = pd.read_csv(path)
    except Exception:
        return {}
    off = g[g["alice_gain"].notna() & g["bob_gain"].notna()]
    if off.empty:
        return {}
    rec = {"n_offers": int(len(off))}
    a = off[off["player"] == "Alice"]
    b = off[off["player"] == "Bob"]
    if len(a):
        rec["alice_first_alice_gain"] = float(a.iloc[0]["alice_gain"])
        rec["alice_first_round"] = int(a.iloc[0]["round"])
    if len(b):
        rec["bob_first_alice_gain"] = float(b.iloc[0]["alice_gain"])
        rec["bob_first_round"] = int(b.iloc[0]["round"])
    return rec


def build_cohort(label: str, stem: str, subset: str, uid: str | None,
                 config_dir: str, data_root: str) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(config_dir, f"{stem}_with_stats.csv"))
    raw = pd.DataFrame([_first_offers(os.path.join(game_dir(gid, data_root, subset, uid),
                                                   "game.csv"))
                        for gid in d["game_id"]], index=d.index)
    d = d.join(raw)
    n_missing = int(d["alice_first_alice_gain"].isna().sum())
    if n_missing:
        print(f"[warn] {label}: {n_missing}/{len(d)} games without a parsable raw game.csv")

    # human role: the Phase-2 CSV carries it; the Phase-1 one does not.
    if "human_role" not in d.columns:
        p1_human = d["player_1_args_model_name"].astype(str).str.startswith("human")
        d["human_role"] = np.where(p1_human, "Alice", "Bob")
    d["role"] = d["human_role"]

    M = d["game_args_money_to_divide"].astype(float)
    deal = d["result"].astype(str).str.contains("accept", case=False, na=False)
    d["deal"] = deal
    # NOMINAL realised shares; non-agreement (reject / walkaway) pays 0/0.
    d["alice_share"] = np.where(deal, d["alice_gain"] / M, 0.0)
    d["bob_share"] = np.where(deal, d["bob_gain"] / M, 0.0)
    d["human_share"] = np.where(d["role"] == "Alice", d["alice_share"], d["bob_share"])

    # Alice's opening claim, as her own share of the pie (always observed).
    d["alice_first_self"] = d["alice_first_alice_gain"] / M
    # Bob's first offer, as the share it leaves Alice (round 2; NaN if the game
    # ended in round 1).
    d["bob_first_to_alice"] = d["bob_first_alice_gain"] / M
    # The opponent's first offer, as the share it leaves the HUMAN.
    d["opp_first_to_human"] = np.where(d["role"] == "Bob",
                                       1.0 - d["alice_first_self"],
                                       d["bob_first_to_alice"])
    # Did the human accept that offer on the spot? human=Bob -> ends in round 1;
    # human=Alice -> ends in round 2 (Bob's first offer is a round-2 offer).
    d["immediate_accept"] = np.where(d["role"] == "Bob",
                                     (d["rounds_played"] == 1) & deal,
                                     (d["rounds_played"] == 2) & deal).astype(int)
    d["early_agreement"] = ((d["rounds_played"] <= 2) & deal).astype(int)
    d["ended_round1"] = (d["rounds_played"] == 1).astype(int)
    d["opponent"] = np.where(d["role"] == "Alice",
                             d["player_2_args_model_name"], d["player_1_args_model_name"])
    d["cohort"] = label
    d["log_money"] = np.log10(M)
    d["cluster"] = label + "|" + d[CFG_COLS].astype(str).agg("|".join, axis=1)
    keep = ["cohort", "game_id", "role", "opponent", "deal", "rounds_played", "result",
            "alice_share", "bob_share", "human_share", "alice_first_self",
            "bob_first_to_alice", "opp_first_to_human", "immediate_accept",
            "early_agreement", "ended_round1", "log_money", "cluster"] + CFG_COLS
    return d[keep]


def main():
    os.makedirs(OUT, exist_ok=True)
    gl = pd.concat([build_cohort(lbl, stem, sub, None, CONFIG_DIR, DATA_ROOT)
                    for lbl, stem, sub in COHORTS], ignore_index=True)
    gl.to_csv(f"{OUT}/game_level.csv", index=False)
    print(f"wrote {OUT}/game_level.csv ({len(gl)} games)")


if __name__ == "__main__":
    main()
