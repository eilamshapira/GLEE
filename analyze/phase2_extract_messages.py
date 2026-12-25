"""
Extract EVERY free-text message from the Phase-2 arm-based collection.

Data: Data/llm_vs_llm_v2/<family>/<c>/<c>/<c>/<GAMEID>/{config.json, game.csv, log_player_N.csv}
(classic layout; the runner's per-schedule-row layout <root>/<game_uid>/<family>/...
is accepted too, see analyze/data_paths.py). Each game's schedule row
game_uid = "<fam>-s####-<alice_arm>--<bob_arm>" (fam in {barg, nego, pers}; arm ids
contain single dashes, the two arms are separated by "--") comes from config.json.
Only game dirs with a final game.csv count.

Reuses the per-game extraction logic from extract_all_messages.py (same message
rows + context fields) by pointing its module-level ROOT at the dataset root,
whose <family>/<g[0]>/<g[1]>/<g[2]>/<gid> is the classic gdir() shape.

Output: output/text_analysis/phase2_messages_{family}.parquet with the SAME
columns as the classic messages_{family}.parquet, plus:
    model      -> the speaker's ARM id (arm = model identity in Phase 2)
    model_name -> raw litellm model_name from config.json for the speaker
    game_uid, alice_arm, bob_arm, msg_ordinal

msg_id is CONTENT-KEYED: sha1 of (game_uid, game_id, within-game message
ordinal), so it is invariant to how many games exist in the corpus at
extraction time, and to where the data sits on disk.

Text-only filtering mirrors the classic script, read from each config.json:
persuasion seller_message_type == "text"; bargaining/negotiation
messages_allowed == true.

Usage: python analyze/phase2_extract_messages.py --out output/text_analysis
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import namedtuple

import pandas as pd

sys.path.append(os.path.dirname(__file__))
import extract_all_messages as eam
from data_paths import DATA, LLM_V2, iter_games

BASE = str(DATA / LLM_V2)
FAMILY_OF_PREFIX = {"barg": "bargaining", "nego": "negotiation", "pers": "persuasion"}
UID_RE = re.compile(r"^(barg|nego|pers)-s(\d+)-(.+?)--(.+)$")

# Same text-only filters as the classic extractor, but read from config.json.
TEXT_GAME = {
    "persuasion": lambda ga: ga.get("seller_message_type") == "text",
    "bargaining": lambda ga: ga.get("messages_allowed") is True,
    "negotiation": lambda ga: ga.get("messages_allowed") is True,
}

Row = namedtuple("Row", ["game_id", "p1", "p2"])  # what eam.EXTRACT expects


def make_msg_id(family, uid, gid, ordinal):
    """CONTENT-KEYED message id: a stable function of the message's identity
    (game_uid, game_id, within-game ordinal), NOT of its row position at
    extraction time. Re-extracting after more games land MUST NOT change the
    id of an existing message — judge verdicts join on msg_id."""
    h = hashlib.sha1(f"{uid}|{gid}|{ordinal}".encode()).hexdigest()[:16]
    return f"phase2_{family[:4]}_{h}"


def parse_uid(uid):
    m = UID_RE.match(uid)
    if not m:
        return None
    return {"family": FAMILY_OF_PREFIX[m.group(1)], "seed": m.group(2),
            "alice_arm": m.group(3), "bob_arm": m.group(4)}


def speaker_model_name(r, cfg):
    """Raw model_name of the message's speaker (persuasion rows are always Alice)."""
    is_alice = r.get("player_name", "Alice") == "Alice"
    key = "player_1_args" if is_alice else "player_2_args"
    return cfg.get(key, {}).get("model_name")


def run(args):
    os.makedirs(args.out, exist_ok=True)
    skipped = {"unparsed_uid": 0, "bad_config": 0}

    for family in args.families:
        n_games, n_text = 0, 0
        out_rows = []
        games = iter_games(args.base, family)
        for i, (uid, gd) in enumerate(games):
            info = parse_uid(uid or "")
            if info is None:
                skipped["unparsed_uid"] += 1
                continue
            n_games += 1
            try:
                with open(gd / "config.json") as f:
                    cfg = json.load(f)
            except Exception:
                skipped["bad_config"] += 1
                continue
            if not TEXT_GAME[family](cfg.get("game_args", {})):
                continue
            n_text += 1
            gid = gd.name
            eam.ROOT = str(gd.parents[4])  # classic gdir(): ROOT/family/g0/g1/g2/gid
            for j, r in enumerate(eam.EXTRACT[family](Row(gid, info["alice_arm"], info["bob_arm"]))):
                r["msg_id"] = make_msg_id(family, uid, gid, j)
                r["msg_ordinal"] = j
                r["model_name"] = speaker_model_name(r, cfg)
                r["game_uid"] = uid
                r["alice_arm"] = info["alice_arm"]
                r["bob_arm"] = info["bob_arm"]
                out_rows.append(r)
            if (i + 1) % 2000 == 0:
                print(f"  {family}: {i+1}/{len(games)} games, {len(out_rows)} messages so far", flush=True)
        df = pd.DataFrame(out_rows)
        if len(df):
            assert df["msg_id"].is_unique, f"{family}: msg_id collision — identity fields not unique"
            df = df[["msg_id"] + [c for c in df.columns if c != "msg_id"]]
        out = os.path.join(args.out, f"phase2_messages_{family}.parquet")
        df.to_parquet(out, index=False)
        print(f"[ok] {family}: {len(df)} messages from {n_text} text games "
              f"({n_games} final games) -> {out}", flush=True)
    print(f"[done] skipped: {skipped}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["persuasion", "bargaining", "negotiation"])
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="output/text_analysis")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
