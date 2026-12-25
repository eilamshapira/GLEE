"""
Trace audit, step 1: extract per-decision reasoning traces for the Phase-2
bargaining interior subset (complete info, max_rounds=99, both deltas<1)
and join each trace to its equilibrium classification.

Only the 6 Gemini thinking arms expose reasoning_content in raw_calls jsonl:
    g25-flash-t512, g25-flash-default, g35-flash-low, g35-flash-high,
    g31-pro-low, g31-pro-high
(OpenAI reasoning arms return only reasoning token counts; t0/lite/gpt-4o*/llama
have no thinking.)

Method
------
1. Interior per-decision equilibrium rows come from
   output/equilibrium/llm_vs_llm_v2_bargaining_decision_level.csv (built by
   analyze/equilibrium.py --subset llm_vs_llm_v2; propose rows: outcome==\"equal\"
   <=> offer within CLASS_TOL=0.5% of the stationary Rubinstein SPE share).
2. Config covariates (game_uid, arms, deltas, money, messages_allowed) join
   from output/configs/llm_vs_llm_v2_bargaining_with_stats.csv on game_id.
3. For every interior game with a Gemini-thinking actor, replay the call log:
   raw_calls_player_N.jsonl records are grouped into TURNS (a turn = one game
   action; retries share the turn). Grouping key: n_conv_messages changes OR
   attempt counter resets. The trace of a turn = reasoning_content of the LAST
   status=="ok" record in the group (the attempt that produced the action).
4. Turn k of player P (in file order) is aligned to P's k-th action row in
   game.csv (row order = chronological). Games where the counts disagree are
   dropped and counted.

trace_id is CONTENT-KEYED (same convention as phase2_extract_messages.py::
make_msg_id): sha1 of \"game_uid|game_id|round|role\" -> invariant to corpus
growth, so judge verdicts can safely join on it forever.

Output: output/text_analysis/phase2_traces_bargaining.parquet
Usage:  python analyze/trace_audit_extract.py
"""
import hashlib
import json
import os
from collections import Counter

import pandas as pd

from data_paths import DATA as _DATA, LLM_V2, game_dir as _game_dir

DL_CSV = "output/equilibrium/llm_vs_llm_v2_bargaining_decision_level.csv"
CFG_CSV = "output/configs/llm_vs_llm_v2_bargaining_with_stats.csv"
OUT = "output/text_analysis/phase2_traces_bargaining.parquet"
DATA = str(_DATA / LLM_V2)

THINKING_GEMINI = [
    "g25-flash-t512", "g25-flash-default",
    "g35-flash-low", "g35-flash-high",
    "g31-pro-low", "g31-pro-high",
]


def make_trace_id(game_uid: str, game_id: str, rnd: int, role: str) -> str:
    """Content-keyed id: sha1(game_uid|game_id|round|role)[:16]."""
    h = hashlib.sha1(f"{game_uid}|{game_id}|{rnd}|{role}".encode()).hexdigest()[:16]
    return f"phase2_trace_{h}"


def game_dir(game_uid: str, game_id: str) -> str:
    return _game_dir(DATA, "bargaining", game_id, game_uid)


def group_turns(jsonl_path: str):
    """Split a player's raw_calls jsonl into turn-groups; return, per turn,
    the LAST successful record (or None) + bookkeeping."""
    turns = []
    cur = []
    prev_nconv, prev_attempt = None, None
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            nconv, attempt = rec.get("n_conv_messages"), rec.get("attempt", 0)
            new_turn = (
                prev_nconv is None
                or nconv != prev_nconv
                or (attempt is not None and prev_attempt is not None and attempt <= prev_attempt)
            )
            if new_turn and cur:
                turns.append(cur)
                cur = []
            cur.append(rec)
            prev_nconv, prev_attempt = nconv, attempt
    if cur:
        turns.append(cur)

    out = []
    for grp in turns:
        ok = [r for r in grp if r.get("status") == "ok"]
        rec = ok[-1] if ok else None
        out.append((rec, len(grp)))
    return out


def trace_of(rec):
    if rec is None:
        return None, None
    msg = ((rec.get("response_raw") or {}).get("choices") or [{}])[0].get("message") or {}
    return msg.get("reasoning_content"), msg.get("content")


def main():
    dl = pd.read_csv(DL_CSV)
    cfg = pd.read_csv(CFG_CSV, usecols=[
        "game_id", "game_uid", "alice_arm", "bob_arm",
        "game_args_delta_1", "game_args_delta_2",
        "game_args_money_to_divide", "game_args_messages_allowed",
        "game_args_max_rounds", "game_args_complete_information",
    ])
    assert cfg.game_id.is_unique
    dl = dl.merge(cfg, on="game_id", how="left", validate="many_to_one")
    assert dl.game_uid.notna().all(), "decision-level game missing from config CSV"
    # Interior guard (the no-suffix decision CSV is already the interior regime).
    assert ((dl.game_args_delta_1 < 1) & (dl.game_args_delta_2 < 1)).all()
    assert (dl.game_args_max_rounds == 99).all() and dl.game_args_complete_information.all()

    # Games in which at least one actor is a Gemini thinking arm.
    keep = dl[dl.actor_model.isin(THINKING_GEMINI)]
    games = keep[["game_id", "game_uid"]].drop_duplicates()
    print(f"interior decision rows: {len(dl)} | rows by Gemini-thinking actors: {len(keep)} "
          f"| games to parse: {len(games)}")

    rows, skipped = [], Counter()
    for n_done, (_, grow) in enumerate(games.iterrows(), 1):
        gid, uid = grow.game_id, grow.game_uid
        gdir = game_dir(uid, gid)
        gcsv = os.path.join(gdir, "game.csv")
        if not os.path.exists(gcsv):
            skipped["no_game_csv"] += 1
            continue
        cfg_j = json.load(open(os.path.join(gdir, "config.json")))
        p1_name = cfg_j["player_1_args"].get("public_name", "Alice")
        role_to_player = {p1_name: 1, cfg_j["player_2_args"].get("public_name", "Bob"): 2}

        g = pd.read_csv(gcsv)
        sub_dl = dl[dl.game_id == gid]
        meta = sub_dl.iloc[0]

        # Per-role ordered action list from game.csv (row order = chronology).
        actions = {r: [] for r in role_to_player}
        for _, arow in g.iterrows():
            pl = arow.get("player")
            if pl in actions:
                actions[pl].append(arow)

        for role, player_no in role_to_player.items():
            arm = meta.alice_arm if role == "Alice" else meta.bob_arm
            if arm not in THINKING_GEMINI:
                continue
            jl = os.path.join(gdir, f"raw_calls_player_{player_no}.jsonl")
            if not os.path.exists(jl):
                skipped["no_raw_calls"] += 1
                continue
            turns = group_turns(jl)
            if len(turns) != len(actions[role]):
                skipped["turn_count_mismatch"] += 1
                continue
            for (rec, n_att), arow in zip(turns, actions[role]):
                rnd = int(arow["round"])
                node = "respond" if pd.notna(arow.get("decision")) else "propose"
                reasoning, content = trace_of(rec)
                m = sub_dl[(sub_dl["round"] == rnd) & (sub_dl.node == node)
                           & (sub_dl.role == role)]
                if not len(m):
                    skipped["no_decision_row"] += 1
                    continue
                m = m.iloc[0]
                rows.append(dict(
                    trace_id=make_trace_id(uid, gid, rnd, role),
                    game_uid=uid, game_id=gid, round=rnd, node=node, role=role,
                    arm=arm, opponent_arm=(meta.bob_arm if role == "Alice" else meta.alice_arm),
                    delta_1=float(meta.game_args_delta_1),
                    delta_2=float(meta.game_args_delta_2),
                    actor_delta=float(meta.game_args_delta_1 if role == "Alice"
                                      else meta.game_args_delta_2),
                    money_to_divide=float(meta.game_args_money_to_divide),
                    messages_allowed=bool(meta.game_args_messages_allowed),
                    eq_reference=float(m.eq_reference), realized=float(m.realized),
                    advantage=float(m.advantage), outcome=m.outcome,
                    at_spe=(m.outcome == "equal") if node == "propose" else None,
                    offer_acceptable=m.offer_acceptable if node == "propose" else None,
                    decision=m.decision if node == "respond" else None,
                    spe_optimal=m.spe_optimal if node == "respond" else None,
                    reasoning=reasoning, answer=content,
                    reasoning_len=len(reasoning) if reasoning else 0,
                    n_attempts=n_att,
                    ts=(rec or {}).get("ts"),
                ))
        if n_done % 500 == 0:
            print(f"  parsed {n_done}/{len(games)} games "
                  f"({len(rows)} traces, skipped={dict(skipped)})", flush=True)

    df = pd.DataFrame(rows)
    assert df.trace_id.is_unique, "trace_id collision"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"\nwrote {len(df)} traces -> {OUT}")
    print("skips:", dict(skipped))
    print("\ntraces per arm x node (non-empty reasoning in parens):")
    piv = df.assign(nonempty=df.reasoning_len > 0).pivot_table(
        index="arm", columns="node", values="nonempty", aggfunc=["count", "sum"])
    print(piv)
    print("\nproposer rows: at_spe rate per arm:")
    prop = df[df.node == "propose"]
    print(prop.groupby("arm").at_spe.agg(["count", "mean"]).round(3))


if __name__ == "__main__":
    main()
