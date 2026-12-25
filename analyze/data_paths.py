"""Where each GLEE dataset lives on disk, and how to walk it.

``prepare_data.py --raw`` extracts the released games to ``Data/``, one folder per
dataset, each in the layout ``<family>/<c>/<c>/<c>/<GAMEID>/``:

    llm_vs_llm/            Phase 1 (April 2025), LLM vs LLM
    human_vs_llm/          Phase 1, humans vs one LLM
    llm_vs_llm_v2/         Phase 2 (July 2026), 15 arms, 38,052 games
    human_vs_llm_v2/       Phase 2, humans vs 13 Phase-2 arms, 1,719 games
    naturalistic_framing/  prompt-framing ablation, 1,077 games

``game_uid`` is the schedule row of a
Phase-2 game, stored in its config.json as ``experiment_name = "<dataset>/<game_uid>"``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "Data"

LLM_V1 = "llm_vs_llm"
HUMAN_V1 = "human_vs_llm"
LLM_V2 = "llm_vs_llm_v2"
HUMAN_V2 = "human_vs_llm_v2"

FAMILIES = ("bargaining", "negotiation", "persuasion")


def dataset_dir(tag: str, data_root: os.PathLike | str = DATA) -> Path:
    """Folder holding the games behind ``output/configs/<tag>_*.csv``."""
    return Path(data_root) / tag


def game_uid_of(config: dict) -> str | None:
    """The Phase-2 schedule row a game came from, or None for other datasets."""
    name = config.get("experiment_name") or ""
    head, sep, uid = name.partition("/")
    return uid if sep and uid else None


def is_flat(root: os.PathLike | str, family: str) -> bool:
    """True when ``root`` holds games in the classic ``<family>/...`` layout."""
    return Path(root, family).is_dir()


def game_dir(root: os.PathLike | str, family: str, game_id: str,
             game_uid: str | None = None) -> str:
    """Directory of one game, for the classic or the per-schedule-row layout.

    The per-schedule-row layout (``<root>/<game_uid>/<family>/...``) is used only
    when ``root`` is not itself in the classic layout, so a ``game_uid`` column
    carried by a flat dataset's CSV is ignored.
    """
    parts = [str(root)]
    if game_uid and not is_flat(root, family):
        parts.append(game_uid)
    parts += [family, game_id[0], game_id[1], game_id[2], game_id]
    return os.path.join(*parts)


def iter_games(root: os.PathLike | str, family: str):
    """Yield ``(game_uid, game_dir)`` for every completed game under ``root``.

    Completed = a final ``game.csv`` in the game directory; failed attempts
    (``failure_report.txt`` + ``.partial/``) are skipped. Works on both layouts;
    in the classic layout ``game_uid`` comes from config.json (None if absent).
    Ordered by (game_uid, game_id), which is the order the per-schedule-row walk
    used, so tables built from either layout come out identical.
    """
    root = Path(root)
    found = []
    if is_flat(root, family):
        for cfg in root.glob(f"{family}/*/*/*/*/config.json"):
            gdir = cfg.parent
            if not (gdir / "game.csv").exists():
                continue
            with open(cfg, "r", encoding="utf-8") as handle:
                uid = game_uid_of(json.load(handle))
            found.append((uid, gdir))
    else:
        for cfg in root.glob(f"*/{family}/*/*/*/*/config.json"):
            gdir = cfg.parent
            if ".partial" in cfg.parts or not (gdir / "game.csv").exists():
                continue
            found.append((cfg.relative_to(root).parts[0], gdir))
    found.sort(key=lambda r: (r[0] or "", r[1].name))
    return found
