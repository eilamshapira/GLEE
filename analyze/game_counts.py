"""Exact game / decision / message / word counts for the paper's game-statistics table.

Counts use the definitions of analyze/basic_statistics.py (the script behind the
published Phase-1 table):
  games      = completed games (final game.csv)
  decisions  = non-null entries of game.csv "decision"
  messages   = non-null entries of game.csv "message"
  words      = whitespace-split words over those messages
  reasoning  = whitespace-split words of returned reasoning_content (calls.parquet),
               as in analyze/phase2_reasoning_stats.py

Game-level flags (in_paper_analysis), model names and game_args come from the release
games tables, so the counts line up with the Hugging Face package one-to-one.

Usage (after prepare_data.py --raw):
  python analyze/game_counts.py --release DATASET_DIR --out output/game_counts
Writes per_game.parquet, table2_counts.csv, phase1_cells.csv, phase1_pairs.csv,
phase1_roles.csv and summary.json under --out.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_paths import iter_games  # noqa: E402

FAMS = ("bargaining", "negotiation", "persuasion")
DATASETS = ("llm_vs_llm", "human_vs_llm", "llm_vs_llm_v2", "human_vs_llm_v2")
CONFIGS_PER_FAMILY = {"bargaining": 384, "negotiation": 576, "persuasion": 360}
PROVIDER_PREFIX = r"^(vertex_ai|xai|openai|anthropic|google|mistral)/"  # as interactions_ci.canonical_model
COLS = ["games", "decisions", "messages", "words", "reasoning_words"]


def count_game(job):
    ds, fam, gdir = job
    d = pd.read_csv(os.path.join(gdir, "game.csv"))
    msg = d["message"].dropna() if "message" in d.columns else pd.Series(dtype=object)
    dec = d["decision"].dropna() if "decision" in d.columns else pd.Series(dtype=object)
    words = int(msg.astype(str).str.split().str.len().sum()) if len(msg) else 0
    return ds, fam, os.path.basename(gdir), len(dec), len(msg), words


def n_words(s):
    return len(s.split()) if isinstance(s, str) else 0


def per_game(release: Path, workers: int) -> pd.DataFrame:
    jobs = [(ds, f, str(g)) for ds in DATASETS for f in FAMS for _, g in iter_games(f"Data/{ds}", f)]
    with Pool(workers) as p:
        rows = p.map(count_game, jobs, chunksize=256)
    pg = pd.DataFrame(rows, columns=["dataset", "family", "game_id", "decisions", "messages", "words"])
    meta = []
    for ds in DATASETS:
        for f in FAMS:
            g = pd.read_parquet(release / "data" / ds / f / "games.parquet")
            args = [c for c in g.columns if c.startswith("game_args_")]
            g["cfg"] = g[args].astype(str).agg("|".join, axis=1)
            g = g[["game_id", "in_paper_analysis", "player_1_args_model_name",
                   "player_2_args_model_name", "cfg"]].assign(dataset=ds, family=f)
            calls = release / "data" / ds / f / "calls.parquet"
            if calls.exists():
                c = pd.read_parquet(calls, columns=["game_id", "reasoning_content"])
                rw = c.assign(w=c.reasoning_content.map(n_words)).groupby("game_id").w.sum()
                g["reasoning_words"] = g.game_id.map(rw).fillna(0).astype(int)
            else:
                g["reasoning_words"] = 0
            meta.append(g)
    m = pg.merge(pd.concat(meta), on=["dataset", "family", "game_id"], how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), m["_merge"].value_counts()
    m = m.drop(columns="_merge")
    m["games"] = 1
    for k in (1, 2):
        m[f"m{k}"] = m[f"player_{k}_args_model_name"].str.replace(PROVIDER_PREFIX, "", regex=True)
    return m


def by_family(x: pd.DataFrame) -> pd.DataFrame:
    t = x.groupby("family")[COLS].sum().reindex(list(FAMS)).fillna(0).astype(int)
    t.loc["total"] = t.sum()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="../GLEE_release")
    ap.add_argument("--out", default="output/game_counts")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = per_game(Path(a.release), a.workers)
    d.to_parquet(out / "per_game.parquet")
    ds, ana = d.dataset, d.in_paper_analysis.astype(bool)

    sets = {
        "P1_llm_all": ds == "llm_vs_llm",
        "P1_llm_analyzed": (ds == "llm_vs_llm") & ana,
        "P1_human": ds == "human_vs_llm",
        "P1_old_row_llm_analyzed_plus_human": ds.isin(["llm_vs_llm", "human_vs_llm"]) & ana,
        "P2_llm_all": ds == "llm_vs_llm_v2",
        "P2_llm_analyzed": (ds == "llm_vs_llm_v2") & ana,
        "P2_human": ds == "human_vs_llm_v2",
        "Both_A_llm_all": ds.isin(["llm_vs_llm", "llm_vs_llm_v2"]),
        "Both_B_llm_analyzed": ds.isin(["llm_vs_llm", "llm_vs_llm_v2"]) & ana,
        "Both_mixed_P1analyzed_P2all": ((ds == "llm_vs_llm") & ana) | (ds == "llm_vs_llm_v2"),
        "Human_all": ds.isin(["human_vs_llm", "human_vs_llm_v2"]),
    }
    tables = []
    for name, sel in sets.items():
        t = by_family(d[sel]).reset_index().rename(columns={"index": "family"})
        t.insert(0, "set", name)
        tables.append(t)
    pd.concat(tables).to_csv(out / "table2_counts.csv", index=False)

    p1 = d[ds == "llm_vs_llm"]
    excl = p1[~p1.in_paper_analysis.astype(bool)]
    cells, pairs, roles = [], [], []
    for label, q in (("all_77467", p1), ("analyzed_76722", p1[p1.in_paper_analysis.astype(bool)])):
        for f in FAMS:
            x = q[q.family == f]
            n_cells = 169 * CONFIGS_PER_FAMILY[f]
            cc = x.groupby(["m1", "m2", "cfg"]).size()
            cells.append({"set": label, "family": f, "games": len(x), "cells": n_cells,
                          "density": len(x) / n_cells, "populated_cells": len(cc),
                          "mode_per_populated_cell": int(cc.mode().iloc[0]),
                          "share_populated_with_1": float(np.mean(cc == 1)), "max_per_cell": int(cc.max()),
                          "distinct_configs": x.cfg.nunique()})
            pc = x.groupby(["m1", "m2"]).size()
            pairs.append({"set": label, "family": f, "n_pairs": len(pc), "median": pc.median(),
                          "min": pc.min(), "q1": pc.quantile(.25), "q3": pc.quantile(.75), "max": pc.max()})
            for role, col in (("player_1", "m1"), ("player_2", "m2")):
                r = x.groupby(col).size()
                roles.append({"set": label, "family": f, "role": role, "n_llms": len(r),
                              "mean": r.mean(), "min": r.min(), "max": r.max()})
    pd.DataFrame(cells).to_csv(out / "phase1_cells.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "phase1_pairs.csv", index=False)
    pd.DataFrame(roles).to_csv(out / "phase1_roles.csv", index=False)

    summary = {
        "phase1_excluded": {"n": len(excl), "by_family": excl.family.value_counts().to_dict(),
                            "fail_consistency_filter": int(((excl.messages > excl.decisions)
                                                            & (excl.messages > 1)).sum())},
        "phase2_excluded": int(((ds == "llm_vs_llm_v2") & ~ana).sum()),
        "phase1_models": sorted(set(p1.m1) | set(p1.m2)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
