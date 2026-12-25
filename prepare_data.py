"""Prepare the released GLEE data for the analysis scripts.

Downloads the public dataset (https://huggingface.co/datasets/EilamSha/GLEE) and
writes the two inputs that the scripts under ``analyze/`` read:

    output/configs/<dataset>_<family>_with_stats.csv   one row per analysed game
    Data/<dataset>/<family>/<c>/<c>/<c>/<GAMEID>/...    raw game folders (--raw)

Agent names in the CSVs: a Phase-1 model keeps its model name; a Phase-2 model is
named by its arm (model + reasoning setting, e.g. ``g25-flash-t512``); the human
player is ``human`` in human_vs_llm and ``human-phase2`` in human_vs_llm_v2.

Usage:
    python prepare_data.py                    # tables only
    python prepare_data.py --raw              # also the raw game folders
    python prepare_data.py --release DIR      # use a local copy of the dataset
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent
REPO_ID = "EilamSha/GLEE"
FAMILIES = ("bargaining", "negotiation", "persuasion")
DATASETS = ("llm_vs_llm", "llm_vs_llm_v2", "human_vs_llm", "human_vs_llm_v2", "naturalistic_framing")
# human_vs_llm was collected with oTree; its LLM opponent is gemini-1.5-flash.
OTREE_PLAYERS = {"otree": "human", "otree_LLM": "gemini-1.5-flash"}
ARM_DATASETS = ("llm_vs_llm_v2", "human_vs_llm_v2", "naturalistic_framing")


def download(raw: bool) -> Path:
    from huggingface_hub import snapshot_download

    patterns = ["data/*/*/games.parquet", "manifests/*"] + (["raw/*.tar.gz"] if raw else [])
    return Path(snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=patterns))


def with_stats(games: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """One dataset x family table in the schema the analysis scripts expect."""
    df = games[games["in_paper_analysis"]].copy()
    if dataset in ARM_DATASETS:
        for pid, arm in ((1, "alice_arm"), (2, "bob_arm")):
            if dataset == "human_vs_llm_v2":
                df[arm] = df[arm].replace({"human": "human-phase2"})
            df[f"player_{pid}_args_model_name"] = df[arm]
    if dataset == "human_vs_llm":
        for pid in (1, 2):
            col = f"player_{pid}_args_model_name"
            df[col] = df[col].replace(OTREE_PLAYERS)
    # stored as 1.0/0.0/missing; the scripts read the game's True/False
    for col in [c for c in df.columns if c.startswith("round_") and c.endswith("_recommendation")]:
        df[col] = df[col].map({1.0: True, 0.0: False})
    drop = [c for c in df.columns
            if c in ("in_paper_analysis", "config_json", "phase")
            or "_model_kwargs" in c or c in ("player_1_args_delta", "player_2_args_delta")]
    df = df.drop(columns=drop)
    # The scorer (analyze/metrics.py) treats the first column as an index.
    return df[["dataset"] + [c for c in df.columns if c != "dataset"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", type=Path, help="local copy of the dataset (default: download it)")
    ap.add_argument("--raw", action="store_true", help="also extract the raw game folders into Data/")
    args = ap.parse_args()
    release = args.release or download(args.raw)

    out = REPO / "output" / "configs"
    out.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        for family in FAMILIES:
            path = release / "data" / dataset / family / "games.parquet"
            if not path.exists():
                continue
            df = with_stats(pd.read_parquet(path), dataset)
            df.to_csv(out / f"{dataset}_{family}_with_stats.csv", index=False)
            print(f"{dataset}/{family}: {len(df):,} games")

    if args.raw:
        for dataset in DATASETS:
            with tarfile.open(release / "raw" / f"{dataset}.tar.gz", "r:gz") as tar:
                # games already in the repository are left as they are
                new = [m for m in tar if m.isfile() and not (REPO / "Data" / m.name).exists()]
                tar.extractall(REPO / "Data", members=new, filter="data")
            print(f"Data/{dataset}: {len(new):,} files extracted")


if __name__ == "__main__":
    main()
