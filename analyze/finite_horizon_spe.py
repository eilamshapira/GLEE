"""Finite-horizon (known deadline) bargaining SPE via backward induction.

Companion to analyze/equilibrium.py, which covers the effectively-infinite
horizon (T=99). Here the horizon is finite and KNOWN to the players
(max_rounds = 12 in the GLEE grid), so the SPE is the backward-induction
solution:

    s(T) = 1                                  (last-round proposer keeps all)
    s(t) = 1 - delta_{prop(t+1)} * s(t+1)     (offer the responder exactly the
                                               discounted value of proposing next)

where prop(t) alternates (Alice odd rounds, Bob even) and s(t) is the share of
the round-t proposer. The responder's reservation at round t is
delta_resp * s(t+1) (0 at t=T). Scoring mirrors equilibrium.py exactly:
a proposer is at-SPE when |claimed share - s(t)| <= tol; a responder is correct
when it accepts iff offered >= reservation (accepting MORE generous offers is
correct).

Sanity checks (run automatically):  T=1 -> ultimatum;  T large -> Rubinstein.

Usage:
    python analyze/finite_horizon_spe.py --subset llm_vs_llm_v2 [--subset llm_vs_llm]
Outputs:
    output/equilibrium/finite/{subset}_finite12_decision_level.csv
    output/equilibrium/finite/{subset}_finite12_saturation.csv (per-arm summary)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from equilibrium import (  # noqa: E402
    CLASS_TOL, _classify, _short_model, game_dir_from_id, rubinstein_shares,
)


def finite_horizon_shares(delta_1: float, delta_2: float, T: int):
    """Backward-induction SPE of the T-round alternating-offers game.

    Returns two length-T lists (1-indexed conceptually, index t-1 in the list):
      prop_share[t-1]  — the share the round-t proposer keeps in equilibrium
      reservation[t-1] — the round-t responder's continuation value (as a
                         fraction of the pie at round t); accept iff offered >= it.
    Alice proposes at odd t, Bob at even t; delta_1 is Alice's discount factor.
    """
    prop_share = [np.nan] * T
    reservation = [np.nan] * T
    prop_share[T - 1] = 1.0
    reservation[T - 1] = 0.0
    for t in range(T - 1, 0, -1):          # t = T-1 ... 1
        next_proposer_delta = delta_1 if (t + 1) % 2 == 1 else delta_2
        cont = next_proposer_delta * prop_share[t]     # responder's value of waiting
        reservation[t - 1] = cont
        prop_share[t - 1] = 1.0 - cont
    return prop_share, reservation


def _sanity():
    # T=1: ultimatum — proposer takes all.
    s, r = finite_horizon_shares(0.9, 0.8, 1)
    assert s[0] == 1.0 and r[0] == 0.0
    # Convergence to Rubinstein as T grows (odd T so Alice proposes last too).
    for d1, d2 in [(0.8, 0.9), (0.95, 0.95), (0.9, 1.0)]:
        s, _ = finite_horizon_shares(d1, d2, 201)
        p_star, _ = rubinstein_shares(d1, d2)
        assert abs(s[0] - p_star) < 1e-3, (d1, d2, s[0], p_star)
    # delta=1,1 even T: alternating 1,0 pattern — well-defined (unlike T=inf).
    s, _ = finite_horizon_shares(1.0, 1.0, 12)
    assert s[0] == 0.0 and s[1] == 1.0
    print("sanity checks passed (ultimatum, Rubinstein limit, delta=1 pattern)")


def load_finite_subset(config_dir: str, subset: str, T: int) -> pd.DataFrame:
    path = os.path.join(config_dir, f"{subset}_bargaining_with_stats.csv")
    df = pd.read_csv(path)
    df = df[(df["game_args_complete_information"] == True)  # noqa: E712
            & (df["game_args_max_rounds"] == T)].copy()
    df["delta_1"] = df["game_args_delta_1"].astype(float)
    df["delta_2"] = df["game_args_delta_2"].astype(float)
    d1, d2 = df["delta_1"], df["delta_2"]
    df["delta_regime"] = np.where((d1 < 1) & (d2 < 1), "interior", "with_delta1")
    df["alice_model"] = df["player_1_args_model_name"].map(_short_model)
    df["bob_model"] = df["player_2_args_model_name"].map(_short_model)
    return df


def _parse_game(game_id: str, df_row, data_root: str, subset: str, T: int):
    game_uid = df_row.get("game_uid")
    if not isinstance(game_uid, str):
        game_uid = None
    path = os.path.join(game_dir_from_id(game_id, "bargaining", data_root, subset,
                                         game_uid=game_uid), "game.csv")
    if not os.path.exists(path):
        return []
    try:
        g = pd.read_csv(path)
    except Exception:
        return []

    M = float(df_row["game_args_money_to_divide"])
    prop_share, reservation = finite_horizon_shares(
        float(df_row["delta_1"]), float(df_row["delta_2"]), T)
    alice_model, bob_model = df_row["alice_model"], df_row["bob_model"]

    recs = []
    last_offer = None
    for _, row in g.iterrows():
        player = row.get("player")
        rnd = row.get("round")
        decision = row.get("decision")
        is_offer = pd.notna(row.get("alice_gain")) and pd.notna(row.get("bob_gain"))
        if pd.isna(rnd):
            continue
        t = int(rnd)
        if t < 1 or t > T:
            continue
        if is_offer:
            a_gain, b_gain = float(row["alice_gain"]), float(row["bob_gain"])
            if player == "Alice":
                prop_model, resp_model = alice_model, bob_model
                p_share, r_offered = a_gain / M, b_gain / M
            else:
                prop_model, resp_model = bob_model, alice_model
                p_share, r_offered = b_gain / M, a_gain / M
            adv = p_share - prop_share[t - 1]
            recs.append(dict(
                game_id=game_id, round=t, node="propose",
                actor_model=prop_model, role=player, opponent_model=resp_model,
                eq_reference=prop_share[t - 1], realized=p_share,
                advantage=adv, outcome=_classify(adv),
                offer_acceptable=bool(r_offered >= reservation[t - 1] - CLASS_TOL),
                delta_regime=df_row["delta_regime"],
            ))
            last_offer = (player, r_offered, reservation[t - 1], t, resp_model, prop_model)
        elif pd.notna(decision) and last_offer is not None:
            proposer, r_offered, resv, ornd, resp_model, prop_model = last_offer
            accepted = str(decision).strip().lower() == "accept"
            should_accept = r_offered >= resv - CLASS_TOL
            if accepted and not should_accept:
                kind = "mistaken_accept"
            elif (not accepted) and should_accept:
                kind = "mistaken_reject"
            elif accepted:
                kind = "correct_accept"
            else:
                kind = "correct_reject"
            recs.append(dict(
                game_id=game_id, round=ornd, node="respond",
                actor_model=resp_model,
                role=("Bob" if proposer == "Alice" else "Alice"),
                opponent_model=prop_model,
                eq_reference=resv, realized=r_offered,
                decision=("accept" if accepted else "reject"), spe_optimal=kind,
                delta_regime=df_row["delta_regime"],
            ))
    return recs


def summarize(dl: pd.DataFrame) -> pd.DataFrame:
    """Per-arm offers-at-SPE and responder-correct, interior regime."""
    d = dl[dl["delta_regime"] == "interior"]
    prop = d[d["node"] == "propose"].groupby("actor_model").agg(
        offers_at_spe=("outcome", lambda s: (s == "equal").mean()),
        n_offers=("outcome", "size"))
    resp = d[d["node"] == "respond"].groupby("actor_model").agg(
        responder_correct=("spe_optimal", lambda s: s.str.startswith("correct").mean()),
        n_responses=("spe_optimal", "size"))
    return prop.join(resp, how="outer").reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", action="append", default=None,
                    choices=["llm_vs_llm_v2", "llm_vs_llm"], dest="subsets")
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--config-dir", default="output/configs")
    args = ap.parse_args()
    subsets = args.subsets or ["llm_vs_llm_v2"]

    _sanity()
    outdir = "output/equilibrium/finite"
    os.makedirs(outdir, exist_ok=True)

    for subset in subsets:
        data_root = "Data"  # game_dir_from_id appends the subset itself
        df = load_finite_subset(args.config_dir, subset, args.horizon)
        print(f"[{subset}] complete-info T={args.horizon}: {len(df)} games "
              f"({(df.delta_regime == 'interior').sum()} interior)")
        recs = []
        for i, (_, row) in enumerate(df.iterrows()):
            recs.extend(_parse_game(row["game_id"], row, data_root, subset, args.horizon))
            if (i + 1) % 2000 == 0:
                print(f"  parsed {i + 1}/{len(df)}", flush=True)
        dl = pd.DataFrame(recs)
        dl.to_csv(f"{outdir}/{subset}_finite{args.horizon}_decision_level.csv", index=False)
        summ = summarize(dl)
        summ.to_csv(f"{outdir}/{subset}_finite{args.horizon}_saturation.csv", index=False)
        with pd.option_context("display.width", 160):
            print(summ.sort_values("offers_at_spe", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
