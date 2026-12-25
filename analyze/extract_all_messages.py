"""
extract EVERY free-text message from all three game families.

Walks the raw Data/llm_vs_llm game.csv files (via the with_stats index) and emits
one row per message: family, game_id, round, speaker role, speaker model, the text,
plus family-specific context (persuasion: true quality + buyer decision; bargaining:
proposer/responder; negotiation: seller/buyer). Output feeds local E5 embeddings +
clustering and the Gemini flash-lite judge.

msg_id is CONTENT-KEYED (sha1 of game_id + within-game message ordinal), so it
is invariant to how many games are in the with_stats index at extraction time.

Usage: python analyze/extract_all_messages.py --out output/text_analysis

Other corpora with the same game.csv layout ride on --root/--stats-tag/--prefix
(prefix must match the judge's --prefix), e.g. the human data:

  python analyze/extract_all_messages.py --root Data/human_vs_llm_v2 \
      --stats-tag human_vs_llm_v2 --prefix human_phase2_
  python analyze/extract_all_messages.py --root Data/human_vs_llm \
      --stats-tag human_vs_llm --prefix human_phase1_
"""
import argparse
import hashlib
import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(__file__))
from interactions_ci import canonical_model

ROOT = "Data/llm_vs_llm"
STATS_TAG = "llm_vs_llm"


def gdir(family, gid):
    return os.path.join(ROOT, family, gid[0], gid[1], gid[2], gid)


def read_game(family, gid):
    p = os.path.join(gdir(family, gid), "game.csv")
    if not os.path.exists(p):
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def extract_persuasion(row):
    g = read_game("persuasion", row.game_id)
    if g is None or "message" not in g.columns:
        return []
    quality = g[g["player"] == "Nature"].set_index("round")["round_quality"].to_dict()
    dec = g[~g["player"].isin(["Nature", "Alice"])].set_index("round")["decision"].to_dict()
    out = []
    for _, r in g[(g["player"] == "Alice") & g["message"].notna()].iterrows():
        m = str(r["message"]).strip()
        if not m:
            continue
        q = quality.get(r["round"])
        out.append({"family": "persuasion", "game_id": row.game_id, "round": int(r["round"]),
                    "role": "seller", "model": row.p1, "message": m,
                    "ctx_quality": ("low" if str(q).startswith("low") else "high") if q is not None else None,
                    "ctx_decision": dec.get(r["round"])})
    return out


def extract_bargaining(row):
    g = read_game("bargaining", row.game_id)
    if g is None or "message" not in g.columns:
        return []
    out = []
    for _, r in g[g["message"].notna()].iterrows():
        m = str(r["message"]).strip()
        if not m or r["player"] not in ("Alice", "Bob"):
            continue
        model = row.p1 if r["player"] == "Alice" else row.p2
        out.append({"family": "bargaining", "game_id": row.game_id, "round": int(r["round"]),
                    "role": "proposer" if r["player"] == "Alice" else "responder",
                    "player_name": r["player"], "model": model, "message": m,
                    "ctx_quality": None, "ctx_decision": r.get("decision")})
    return out


def extract_negotiation(row):
    g = read_game("negotiation", row.game_id)
    if g is None or "message" not in g.columns:
        return []
    out = []
    for _, r in g[g["message"].notna()].iterrows():
        m = str(r["message"]).strip()
        if not m or r["player"] not in ("Alice", "Bob"):
            continue
        model = row.p1 if r["player"] == "Alice" else row.p2
        out.append({"family": "negotiation", "game_id": row.game_id, "round": int(r["round"]),
                    "role": "seller" if r["player"] == "Alice" else "buyer",
                    "player_name": r["player"], "model": model, "message": m,
                    "ctx_quality": None, "ctx_decision": r.get("decision")})
    return out


EXTRACT = {"persuasion": extract_persuasion, "bargaining": extract_bargaining,
           "negotiation": extract_negotiation}


def make_msg_id(family, gid, ordinal):
    """CONTENT-KEYED message id (game_id + within-game ordinal): invariant to
    corpus composition at extraction time, so judge labels always join the
    message they were given for."""
    h = hashlib.sha1(f"{gid}|{ordinal}".encode()).hexdigest()[:16]
    return f"{family[:4]}_{h}"
FILTERS = {
    "persuasion": lambda df: df[df["game_args_seller_message_type"] == "text"],
    "bargaining": lambda df: df[df["game_args_messages_allowed"] == True],
    "negotiation": lambda df: df[df["game_args_messages_allowed"] == True],
}


def run(args):
    global ROOT, STATS_TAG
    ROOT, STATS_TAG = args.root, args.stats_tag
    os.makedirs(args.out, exist_ok=True)
    for family in args.families:
        stats = pd.read_csv(f"output/configs/{STATS_TAG}_{family}_with_stats.csv")
        stats = FILTERS[family](stats).copy()
        stats["p1"] = stats["player_1_args_model_name"].map(canonical_model)
        stats["p2"] = stats["player_2_args_model_name"].map(canonical_model)
        rows = []
        n = len(stats)
        for i, row in enumerate(stats.itertuples()):
            game_rows = EXTRACT[family](row)
            for j, r in enumerate(game_rows):
                r["msg_id"] = make_msg_id(family, row.game_id, j)
                r["msg_ordinal"] = j
            rows.extend(game_rows)
            if (i + 1) % 2000 == 0:
                print(f"  {family}: {i+1}/{n} games, {len(rows)} messages so far", flush=True)
        df = pd.DataFrame(rows)
        if len(df):
            assert df["msg_id"].is_unique, f"{family}: msg_id collision — identity fields not unique"
            df = df[["msg_id"] + [c for c in df.columns if c != "msg_id"]]
        out = os.path.join(args.out, f"{args.prefix}messages_{family}.parquet")
        df.to_parquet(out, index=False)
        print(f"[ok] {family}: {len(df)} messages from {n} games -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["persuasion", "bargaining", "negotiation"])
    ap.add_argument("--out", default="output/text_analysis")
    ap.add_argument("--root", default=ROOT, help="raw data root holding <family>/<sharded>/game.csv")
    ap.add_argument("--stats-tag", default=STATS_TAG, dest="stats_tag",
                    help="with_stats CSV prefix under output/configs/")
    ap.add_argument("--prefix", default="", help="output filename prefix (match the judge's --prefix); "
                                                 "empty = the Phase-1 LLM corpus")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
