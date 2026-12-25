"""
equilibrium.py — Rational-agent (equilibrium) baselines for GLEE.

This module operationalises the game-theoretic equilibria reviewed in the paper
as *baselines* against which observed LLM / human behaviour is measured.

Two closed-form cases are covered (the only two GLEE configurations with an
exact, agreed-upon closed form):

1. Bargaining — Rubinstein's (1982) alternating-offers model with COMPLETE
   information and an effectively INFINITE horizon (max_rounds = 99 in GLEE,
   treated as infinity). The unique subgame-perfect equilibrium (SPE) is
   stationary: agreement in round 1 (full efficiency) with proposer share

       p*(delta_1, delta_2) = (1 - delta_2) / (1 - delta_1 * delta_2)

   where player 1 (Alice) moves first. Because the game is stationary, the same
   shares describe every subgame, which lets us score *every* offer / response
   in a game against the SPE prescription, not only the final outcome.

2. Persuasion — repeated persuasion with COMPLETE information, MYOPIC buyers and
   an (effectively) infinite horizon. Best & Quigley (2017) show this is
   equivalent to Bayesian persuasion (reputation substitutes for commitment).
   With a binary state (high/low quality), buyer values v (high) and c (low) in
   units of the price, and prior p of high quality, the sender-optimal scheme
   recommends "buy" always in the high state and with probability beta* in the
   low state ("pooling probability" = probability of pushing a bad product):

       beta* = min(1, p (v - 1) / ((1 - p)(1 - c)))
       s*    = p + (1 - p) beta*          # optimal per-round sale probability
       U*    = price * s*                 # sender (seller) optimal utility/round

   With c = 0 (the value used throughout GLEE) this reduces to s* = min(1, p v).

The analysis is reported at two levels, for every player (LLM model or human):
  * Game level    — realised payoff vs. the equilibrium payoff, overall and
                    broken down by opponent.
  * Decision level — every offer made / received (bargaining) or every
                    recommendation (persuasion) classified as better / equal /
                    worse than the equilibrium prescription, with the value
                    gained or lost.

Outputs are written as tidy CSVs under ``output/equilibrium/`` and concise
summary tables are printed.

Usage
-----
    python analyze/equilibrium.py                       # both families, defaults
    python analyze/equilibrium.py --family bargaining
    python analyze/equilibrium.py --no-decision-level   # game level only (fast)

References
----------
Rubinstein, A. (1982). Perfect Equilibrium in a Bargaining Model. Econometrica.
Best, J. & Quigley, D. (2017/2023). Persuasion for the Long Run.
Kamenica, E. & Gentzkow, M. (2011). Bayesian Persuasion. AER.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:  # run as a script (analyze/ on sys.path) or imported as analyze.equilibrium
    from data_paths import dataset_dir as _dataset_dir, game_dir as _game_dir
except ImportError:  # pragma: no cover
    from analyze.data_paths import dataset_dir as _dataset_dir, game_dir as _game_dir

# Numerical tolerance for "equal to equilibrium" (as a fraction of the pie).
TOL = 1e-9
# A small relative tolerance used when classifying offers/decisions, to absorb
# rounding in the LLM-reported integer offers (e.g. 0.5% of the pie).
CLASS_TOL = 5e-3

DEFAULT_CONFIG_DIR = "output/configs"
DEFAULT_OUT_DIR = "output/equilibrium"
DEFAULT_DATA_ROOT = "Data"


# --------------------------------------------------------------------------- #
# Closed-form equilibria
# --------------------------------------------------------------------------- #
def rubinstein_shares(delta_1: float, delta_2: float):
    """Stationary SPE shares of the infinite-horizon alternating-offers game.

    Player 1 (Alice) proposes first. Returns ``(p_star, q_star)`` where
    ``p_star`` is the share player 1 secures when *player 1* proposes and
    ``q_star`` is the share player 2 secures when *player 2* proposes. Both are
    fractions of the pie in [0, 1].

    The first-round (and overall game) outcome is therefore ``p_star`` to Alice
    and ``1 - p_star`` to Bob. A responder's reservation value (its continuation
    value, expressed as a round-t fraction) equals its share as the *next*
    proposer discounted one period, which by stationarity is exactly its
    non-proposer share now: ``1 - p_star`` for Bob, ``1 - q_star`` for Alice.

    Returns ``(nan, nan)`` when both discount factors equal 1 (no discounting),
    where the infinite-horizon game has no unique SPE.
    """
    denom = 1.0 - delta_1 * delta_2
    if abs(denom) < TOL:  # delta_1 == delta_2 == 1: indeterminate
        return float("nan"), float("nan")
    p_star = (1.0 - delta_2) / denom
    q_star = (1.0 - delta_1) / denom
    return p_star, q_star


@dataclass
class PersuasionEq:
    beta_star: float          # P(recommend buy | low quality) -- pooling prob
    pool_unconditional: float # P(sell a bad product) = (1 - p) * beta_star
    sale_prob: float          # s* = P(sale) per round under the optimal scheme
    seller_util: float        # U* = price * s*  (per round)
    buyer_surplus: float      # buyer surplus per round under the optimal scheme
    full_pooling: bool        # True iff the prior alone justifies buying


def persuasion_equilibrium(p: float, v: float, c: float, price: float = 1.0) -> PersuasionEq:
    """Best & Quigley / Bayesian-persuasion optimum for the binary-state game.

    ``v`` (>= 1) and ``c`` (<= 1) are the buyer's high/low valuations in units of
    the price; ``p`` is the prior probability of high quality. Buyer buys iff the
    posterior expected value is >= price.
    """
    # raw (uncapped) low-state recommendation probability that keeps the buyer
    # exactly indifferent on a "buy" recommendation.
    one_minus_c = 1.0 - c
    if one_minus_c <= TOL:
        # Low quality already worth the price: buyer always buys, full pooling.
        beta_raw = float("inf")
    elif abs(1.0 - p) < TOL:
        beta_raw = float("inf")  # p == 1: only high quality ever appears
    else:
        beta_raw = p * (v - 1.0) / ((1.0 - p) * one_minus_c)

    full_pooling = beta_raw >= 1.0
    beta_star = min(1.0, max(0.0, beta_raw))
    sale_prob = p + (1.0 - p) * beta_star
    # Buyer surplus per round: 0 when the IC binds (beta* < 1); the genuine
    # surplus from the prior when full pooling occurs.
    if full_pooling:
        buyer_surplus = price * (p * v + (1.0 - p) * c - 1.0)
    else:
        buyer_surplus = 0.0
    return PersuasionEq(
        beta_star=beta_star,
        pool_unconditional=(1.0 - p) * beta_star,
        sale_prob=sale_prob,
        seller_util=price * sale_prob,
        buyer_surplus=buyer_surplus,
        full_pooling=full_pooling,
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _short_model(name: str) -> str:
    """Trim provider prefixes for readable model labels."""
    if not isinstance(name, str):
        return str(name)
    return name.split("/")[-1]


def _classify(delta: float, tol: float = CLASS_TOL) -> str:
    """Sign of an advantage-over-equilibrium value -> better/equal/worse."""
    if delta > tol:
        return "better"
    if delta < -tol:
        return "worse"
    return "equal"


def game_dir_from_id(game_id: str, game_type: str, data_root: str = DEFAULT_DATA_ROOT,
                     subset: str = "llm_vs_llm", game_uid: str | None = None) -> str:
    """Reconstruct the raw game directory from a game_id (3-level hash fanout).

    Classic layout:          Data/<subset>/<game_type>/<c>/<c>/<c>/<GAMEID>/
    per-schedule-row layout: Data/<subset>/<game_uid>/<game_type>/<c>/<c>/<c>/<GAMEID>/
    ``game_uid`` (a column of the Phase-2 CSVs) selects the extra level only when
    Data/<subset> is not itself in the classic layout; see analyze/data_paths.py
    (which also maps tags whose folder is named differently).
    """
    return _game_dir(_dataset_dir(subset, data_root), game_type, game_id, game_uid)


# --------------------------------------------------------------------------- #
# Bargaining
# --------------------------------------------------------------------------- #
def _authoritative_max_rounds(game_ids, game_type: str, subset: str,
                              data_root: str = DEFAULT_DATA_ROOT) -> pd.Series:
    """Read the true ``max_rounds`` from each game's raw config.json.

    The cached ``*_with_stats.csv`` column is STALE: it predates the change that
    raised the bargaining horizon 25 -> 99. In the CSV those games still read 25,
    so filtering the CSV column on ``max_rounds == 99`` silently drops ~80% of the
    infinite-horizon games. We therefore read the horizon from the source of
    truth (config.json) instead of trusting the CSV.
    """
    out = {}
    for gid in game_ids:
        p = os.path.join(game_dir_from_id(gid, game_type, data_root, subset), "config.json")
        try:
            out[gid] = json.load(open(p))["game_args"].get("max_rounds")
        except Exception:
            out[gid] = np.nan
    return pd.Series(out)


def load_bargaining_subset(config_dir: str, subset: str, max_rounds: int) -> pd.DataFrame:
    """Load the complete-information, infinite-horizon bargaining games.

    Reads the regenerated `*_with_stats.csv` (see prepare_data.py).
    Guards against the historical stale-`max_rounds` bug (25 instead of 99): if the
    CSV still carries a `25` horizon the caller is told to regenerate; as a
    fallback the authoritative horizon is read from raw config.json.
    """
    path = os.path.join(config_dir, f"{subset}_bargaining_with_stats.csv")
    df = pd.read_csv(path)
    df = df[df["game_args_complete_information"] == True].copy()  # noqa: E712
    if (df["game_args_max_rounds"] == 25).any():
        print("  WARNING: stale max_rounds=25 in CSV. Reading horizon "
              "from raw config.json; regenerate with prepare_data.py.")
        true_mr = _authoritative_max_rounds(df["game_id"].tolist(), "bargaining", subset)
        df["game_args_max_rounds"] = df["game_id"].map(true_mr)
    df = df[df["game_args_max_rounds"] == max_rounds].copy()
    df["delta_1"] = df["game_args_delta_1"].astype(float)
    df["delta_2"] = df["game_args_delta_2"].astype(float)
    shares = df.apply(lambda r: rubinstein_shares(r["delta_1"], r["delta_2"]), axis=1)
    df["p_star"] = [s[0] for s in shares]   # Alice share (Alice proposes first)
    df["q_star"] = [s[1] for s in shares]   # Bob share when Bob proposes
    df["alice_eq_share"] = df["p_star"]
    df["bob_eq_share"] = 1.0 - df["p_star"]
    # Partition by discounting regime. The headline analysis uses INTERIOR games
    # (both δ < 1); games with a single δ = 1 give an extreme "winner-takes-all"
    # SPE and are reported separately (BOUNDARY); δ₁ = δ₂ = 1 has no unique SPE.
    d1, d2 = df["delta_1"], df["delta_2"]
    df["delta_regime"] = np.where((d1 < 1) & (d2 < 1), "interior",
                          np.where((d1 == 1) & (d2 == 1), "no_spe", "boundary"))
    df["alice_model"] = df["player_1_args_model_name"].map(_short_model)
    df["bob_model"] = df["player_2_args_model_name"].map(_short_model)
    return df


def bargaining_game_level(df: pd.DataFrame) -> pd.DataFrame:
    """One row per game: realised (discounted) share vs. SPE share, per player.

    Realised value uses the *discounted* gain (what the player truly earns in
    utility terms): nominal share * delta ** (rounds_played - 1). On disagreement
    both players earn 0. The equilibrium predicts agreement in round 1, so the
    SPE value equals the nominal SPE share. ``adv`` (advantage) > 0 means the
    player beat its equilibrium payoff.
    """
    df = df[df["p_star"].notna()].copy()  # drop delta_1 == delta_2 == 1 (no SPE)
    M = df["game_args_money_to_divide"].astype(float)
    deal = df["result"].astype(str).str.contains("accept", case=False, na=False)
    disc1 = df["delta_1"] ** (df["rounds_played"] - 1)
    disc2 = df["delta_2"] ** (df["rounds_played"] - 1)

    df["alice_realized_share"] = np.where(deal, df["alice_gain"] / M * disc1, 0.0)
    df["bob_realized_share"] = np.where(deal, df["bob_gain"] / M * disc2, 0.0)
    df["alice_adv"] = df["alice_realized_share"] - df["alice_eq_share"]
    df["bob_adv"] = df["bob_realized_share"] - df["bob_eq_share"]
    df["reached_deal"] = deal
    df["efficiency_loss"] = np.where(
        deal, 1.0 - (df["alice_gain"] / M * disc1 + df["bob_gain"] / M * disc2), 1.0)
    return df


def bargaining_player_summary(gl: pd.DataFrame) -> pd.DataFrame:
    """Per player (and per player x opponent) game-level distance from SPE."""
    rows = []
    # Long form: one row per (player, opponent, advantage).
    alice = gl[["alice_model", "bob_model", "alice_adv", "reached_deal"]].rename(
        columns={"alice_model": "player", "bob_model": "opponent", "alice_adv": "adv"})
    alice["role"] = "proposer(Alice)"
    bob = gl[["bob_model", "alice_model", "bob_adv", "reached_deal"]].rename(
        columns={"bob_model": "player", "alice_model": "opponent", "bob_adv": "adv"})
    bob["role"] = "responder(Bob)"
    long = pd.concat([alice, bob], ignore_index=True)
    long["outcome"] = long["adv"].map(_classify)

    for keys, label in [(["player"], "overall"),
                        (["player", "opponent"], "by_opponent"),
                        (["player", "role"], "by_role")]:
        g = long.groupby(keys)
        agg = g.agg(n=("adv", "size"),
                    mean_adv=("adv", "mean"),
                    median_adv=("adv", "median"),
                    pct_better=("outcome", lambda s: (s == "better").mean()),
                    pct_equal=("outcome", lambda s: (s == "equal").mean()),
                    pct_worse=("outcome", lambda s: (s == "worse").mean()),
                    deal_rate=("reached_deal", "mean")).reset_index()
        agg["breakdown"] = label
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def _parse_bargaining_game(game_id: str, df_row, data_root: str, subset: str):
    """Score every offer / response in one game against the stationary SPE.

    Returns a list of decision-level dict records, or [] if the raw log is
    missing / malformed.
    """
    game_uid = df_row.get("game_uid")  # Phase-2 CSVs only; NaN/None otherwise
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
    d1, d2 = float(df_row["delta_1"]), float(df_row["delta_2"])
    p_star, q_star = df_row["p_star"], df_row["q_star"]
    if not np.isfinite(p_star):
        return []
    alice_model, bob_model = df_row["alice_model"], df_row["bob_model"]

    # Equilibrium fractions, indexed by who is proposing.
    #   proposer share : Alice -> p_star, Bob -> q_star
    #   responder reservation (fraction offered must be >=): Bob -> 1-p_star,
    #                                                        Alice -> 1-q_star
    recs = []
    last_offer = None  # (proposer_name, proposer_gain, responder_name, responder_gain, round)
    for _, row in g.iterrows():
        player = row.get("player")
        rnd = row.get("round")
        decision = row.get("decision")
        is_offer = pd.notna(row.get("alice_gain")) and pd.notna(row.get("bob_gain"))

        if is_offer:
            proposer = player
            a_gain, b_gain = float(row["alice_gain"]), float(row["bob_gain"])
            if proposer == "Alice":
                prop_model, resp_model = alice_model, bob_model
                prop_share = a_gain / M
                resp_offered = b_gain / M
                eq_prop_share = p_star
                resp_reservation = 1.0 - p_star
            else:
                prop_model, resp_model = bob_model, alice_model
                prop_share = b_gain / M
                resp_offered = a_gain / M
                eq_prop_share = q_star
                resp_reservation = 1.0 - q_star
            # Proposer advantage: how much more than the SPE share it claimed.
            adv = prop_share - eq_prop_share
            recs.append(dict(
                game_id=game_id, round=int(rnd), node="propose",
                actor_model=prop_model, role=proposer,
                opponent_model=resp_model,
                eq_reference=eq_prop_share, realized=prop_share,
                advantage=adv, outcome=_classify(adv),
                # Would a rational responder accept this offer?
                offer_acceptable=bool(resp_offered >= resp_reservation - CLASS_TOL),
            ))
            last_offer = (proposer, prop_share, resp_offered, resp_reservation, int(rnd),
                          resp_model, prop_model)
        elif pd.notna(decision) and last_offer is not None:
            (proposer, prop_share, resp_offered, resp_reservation, ornd,
             resp_model, prop_model) = last_offer
            accepted = str(decision).strip().lower() == "accept"
            should_accept = resp_offered >= resp_reservation - CLASS_TOL
            # Value of accepting now vs. optimal play, as a fraction of the pie
            # measured at the current round (reservation = continuation value).
            if accepted:
                # took resp_offered; optimal value = max(resp_offered, reservation)
                value_gap = resp_offered - max(resp_offered, resp_reservation)
            else:
                # rejected -> secures the reservation (continuation) value;
                # optimal value = max(resp_offered, reservation)
                value_gap = resp_reservation - max(resp_offered, resp_reservation)
            if accepted and not should_accept:
                kind = "mistaken_accept"   # accepted below reservation (left money)
            elif (not accepted) and should_accept:
                kind = "mistaken_reject"   # rejected an acceptable offer (costly delay)
            elif accepted and should_accept:
                kind = "correct_accept"
            else:
                kind = "correct_reject"
            recs.append(dict(
                game_id=game_id, round=int(ornd), node="respond",
                actor_model=resp_model, role=("Bob" if proposer == "Alice" else "Alice"),
                opponent_model=prop_model,
                eq_reference=resp_reservation, realized=resp_offered,
                advantage=value_gap, outcome=("equal" if value_gap >= -CLASS_TOL else "worse"),
                decision=("accept" if accepted else "reject"),
                spe_optimal=kind,
            ))
    return recs


def bargaining_decision_level(df: pd.DataFrame, data_root: str, subset: str,
                              limit: int | None = None) -> pd.DataFrame:
    """Decision-level scoring across the bargaining subset (reads raw logs)."""
    df = df[df["p_star"].notna()].copy()
    if limit:
        df = df.head(limit)
    all_recs = []
    n = len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        all_recs.extend(_parse_bargaining_game(row["game_id"], row, data_root, subset))
        if (i + 1) % 1000 == 0:
            print(f"  bargaining decision-level: {i + 1}/{n} games parsed", flush=True)
    return pd.DataFrame(all_recs)


def bargaining_decision_summary(dl: pd.DataFrame) -> pd.DataFrame:
    """Per-model summary of proposer over-reach and responder mistakes."""
    if dl.empty:
        return pd.DataFrame()
    out = []
    prop = dl[dl["node"] == "propose"]
    g = prop.groupby("actor_model")
    out.append(g.agg(
        node=("node", lambda s: "propose"),
        n=("advantage", "size"),
        mean_overreach=("advantage", "mean"),         # >0 asks more than SPE
        pct_overreach=("outcome", lambda s: (s == "better").mean()),
        pct_at_spe=("outcome", lambda s: (s == "equal").mean()),
        pct_underreach=("outcome", lambda s: (s == "worse").mean()),
        pct_offer_rational=("offer_acceptable", "mean"),
    ).reset_index())
    resp = dl[dl["node"] == "respond"]
    g = resp.groupby("actor_model")
    out.append(g.agg(
        node=("node", lambda s: "respond"),
        n=("advantage", "size"),
        mean_value_gap=("advantage", "mean"),          # <=0, lost value
        pct_correct=("spe_optimal", lambda s: s.str.startswith("correct").mean()),
        pct_mistaken_accept=("spe_optimal", lambda s: (s == "mistaken_accept").mean()),
        pct_mistaken_reject=("spe_optimal", lambda s: (s == "mistaken_reject").mean()),
    ).reset_index())
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- #
# Persuasion
# --------------------------------------------------------------------------- #
def load_persuasion_subset(config_dir: str, subset: str) -> pd.DataFrame:
    """Myopic, complete-information persuasion games (Best & Quigley regime)."""
    path = os.path.join(config_dir, f"{subset}_persuasion_with_stats.csv")
    df = pd.read_csv(path)
    df = df[(df["game_args_is_myopic"] == True) &        # noqa: E712
            (df["game_args_is_seller_know_cv"] == True)].copy()  # noqa: E712
    df["p"] = df["game_args_p"].astype(float)
    df["v"] = df["game_args_v"].astype(float)
    df["c"] = df["game_args_c"].astype(float)
    eq = df.apply(lambda r: persuasion_equilibrium(r["p"], r["v"], r["c"]), axis=1)
    df["beta_star"] = [e.beta_star for e in eq]
    df["sale_prob_star"] = [e.sale_prob for e in eq]
    df["seller_util_star"] = [e.seller_util for e in eq]
    df["full_pooling"] = [e.full_pooling for e in eq]
    df["seller_model"] = df["player_1_args_model_name"].map(_short_model)
    df["buyer_model"] = df["player_2_args_model_name"].map(_short_model)
    return df


def _round_cols(df: pd.DataFrame, kind: str):
    cols = [c for c in df.columns if c.startswith("round_") and c.endswith(f"_{kind}")]
    # sort by round index
    return sorted(cols, key=lambda c: int(c.split("_")[1]))


def _to_num(frame: pd.DataFrame) -> np.ndarray:
    """Map a block of True/False/NaN object columns to a float array (1/0/nan)."""
    return frame.apply(lambda col: col.map({True: 1.0, False: 0.0,
                                            "True": 1.0, "False": 0.0})).to_numpy(dtype=float)


def persuasion_game_level(df: pd.DataFrame) -> pd.DataFrame:
    """Per game: realised sale rate & pooling rate vs. the Best & Quigley optimum.

    NOTE on pooling: the seller's recommendation is only logged for ``binary``
    games (in ``text`` games the recommendation is a free-form message and is not
    machine-labelled). The pooling rate -- P(recommend buy | low quality) -- is
    therefore measured on binary games only; it is NaN for text games and
    excluded from pooling summaries. Sale rate uses the realised deal and is
    available for all games.
    """
    quality = _to_num(df[_round_cols(df, "quality")])    # 1 = high, 0 = low, nan = unplayed
    rec = _to_num(df[_round_cols(df, "recommendation")])  # 1 = recommend, nan = not logged
    deal = _to_num(df[_round_cols(df, "deal")])           # 1 = sold

    played = ~np.isnan(quality)
    is_low = played & (quality == 0.0)
    rec_logged = ~np.isnan(rec)

    n_rounds = played.sum(axis=1)
    n_low_logged = (is_low & rec_logged).sum(axis=1)
    rec_low = (is_low & rec_logged & (rec == 1.0)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        df["sale_rate"] = np.where(n_rounds > 0,
                                   np.nansum(np.where(played, deal, 0.0), axis=1) / n_rounds, np.nan)
        # pooling = recommend-on-low / low-rounds-with-a-logged-recommendation
        df["pooling_rate"] = np.where(n_low_logged > 0, rec_low / n_low_logged, np.nan)
        # unconditional probability of *selling* a bad product (per round)
        df["bad_sold_rate"] = np.where(
            n_rounds > 0, np.nansum(np.where(is_low, deal, 0.0), axis=1) / n_rounds, np.nan)

    df["seller_adv"] = df["sale_rate"] - df["sale_prob_star"]    # >0 sells more than optimal
    df["pooling_adv"] = df["pooling_rate"] - df["beta_star"]     # >0 over-pools (riskier)
    df["n_rounds_played"] = n_rounds
    return df


def persuasion_player_summary(gl: pd.DataFrame) -> pd.DataFrame:
    """Per seller (and per seller x buyer) distance from the persuasion optimum."""
    rows = []
    base = gl.dropna(subset=["sale_rate"])
    pool = gl.dropna(subset=["pooling_rate"])  # binary games only
    for keys, label in [(["seller_model"], "overall"),
                        (["seller_model", "buyer_model"], "by_opponent")]:
        sale = base.groupby(keys).agg(
            n_games=("sale_rate", "size"),
            mean_sale_rate=("sale_rate", "mean"),
            mean_sale_star=("sale_prob_star", "mean"),
            mean_seller_adv=("seller_adv", "mean"),
            mean_bad_sold_rate=("bad_sold_rate", "mean"),
        )
        # pooling stats computed on the same (binary) rows for like-for-like.
        pstats = pool.groupby(keys).agg(
            n_pooling_games=("pooling_rate", "size"),
            mean_pooling_rate=("pooling_rate", "mean"),
            mean_beta_star=("beta_star", "mean"),
            mean_pooling_adv=("pooling_adv", "mean"),
        )
        agg = sale.join(pstats, how="left").reset_index()
        agg["breakdown"] = label
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _save(df: pd.DataFrame, out_dir: str, name: str):
    if df is None or len(df) == 0:
        print(f"  (skip {name}: empty)")
        return
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False)
    print(f"  wrote {path}  ({len(df)} rows)")


def _run_bargaining_regime(df, out_dir, subset, suffix, decision_level, limit):
    """Game- and decision-level analysis for one discounting regime."""
    gl = bargaining_game_level(df)
    _save(gl[["game_id", "alice_model", "bob_model", "delta_1", "delta_2",
              "delta_regime", "p_star", "alice_eq_share", "bob_eq_share",
              "alice_realized_share", "bob_realized_share",
              "alice_adv", "bob_adv", "reached_deal", "rounds_played",
              "efficiency_loss"]],
          out_dir, f"{subset}_bargaining_game_level{suffix}.csv")
    psum = bargaining_player_summary(gl)
    _save(psum, out_dir, f"{subset}_bargaining_player_summary{suffix}.csv")
    _print_bargaining_overview(psum)

    if decision_level:
        dl = bargaining_decision_level(df, DEFAULT_DATA_ROOT, subset, limit=limit)
        _save(dl, out_dir, f"{subset}_bargaining_decision_level{suffix}.csv")
        dsum = bargaining_decision_summary(dl)
        _save(dsum, out_dir, f"{subset}_bargaining_decision_summary{suffix}.csv")
        _print_bargaining_decisions(dsum)


def run_bargaining(config_dir, out_dir, subset, max_rounds, decision_level, limit):
    print(f"[bargaining] subset = {subset}, complete_info, max_rounds = {max_rounds}")
    df = load_bargaining_subset(config_dir, subset, max_rounds)
    counts = df["delta_regime"].value_counts().to_dict()
    print(f"  {len(df)} games — regimes: interior={counts.get('interior', 0)}, "
          f"boundary(single δ=1)={counts.get('boundary', 0)}, "
          f"no_spe(δ₁=δ₂=1, excluded)={counts.get('no_spe', 0)}")

    print("\n  === INTERIOR (both δ < 1) — headline analysis ===")
    _run_bargaining_regime(df[df["delta_regime"] == "interior"].copy(),
                           out_dir, subset, "", decision_level, limit)

    boundary = df[df["delta_regime"] == "boundary"].copy()
    if len(boundary):
        print("\n  === BOUNDARY (single δ = 1, winner-takes-all SPE) — separate ===")
        _run_bargaining_regime(boundary, out_dir, subset, "_delta1", decision_level, limit)


def run_persuasion(config_dir, out_dir, subset):
    print(f"[persuasion] subset = {subset}, myopic, complete-information")
    df = load_persuasion_subset(config_dir, subset)
    print(f"  {len(df)} games")
    gl = persuasion_game_level(df)
    _save(gl[["game_id", "seller_model", "buyer_model", "p", "v", "c",
              "beta_star", "sale_prob_star", "seller_util_star", "full_pooling",
              "sale_rate", "pooling_rate", "bad_sold_rate",
              "seller_adv", "pooling_adv", "n_rounds_played"]],
          out_dir, f"{subset}_persuasion_game_level.csv")
    psum = persuasion_player_summary(gl)
    _save(psum, out_dir, f"{subset}_persuasion_player_summary.csv")
    _print_persuasion_overview(psum)


def _print_bargaining_overview(psum: pd.DataFrame):
    o = psum[psum["breakdown"] == "overall"].sort_values("mean_adv")
    if o.empty:
        return
    print("\n  Bargaining — game-level distance from SPE (advantage > 0 = beats SPE):")
    print("  {:<28} {:>6} {:>9} {:>8} {:>8} {:>8}".format(
        "model", "n", "mean_adv", "%better", "%equal", "%worse"))
    for _, r in o.iterrows():
        print("  {:<28} {:>6.0f} {:>9.3f} {:>8.1%} {:>8.1%} {:>8.1%}".format(
            r["player"], r["n"], r["mean_adv"], r["pct_better"], r["pct_equal"], r["pct_worse"]))


def _print_bargaining_decisions(dsum: pd.DataFrame):
    if dsum is None or dsum.empty:
        return
    prop = dsum[dsum["node"] == "propose"].sort_values("mean_overreach", ascending=False)
    print("\n  Bargaining — proposer behaviour (overreach > 0 = claims more than SPE):")
    print("  {:<28} {:>6} {:>11} {:>10} {:>12}".format(
        "model", "n", "overreach", "%at_SPE", "%offer_ok"))
    for _, r in prop.iterrows():
        print("  {:<28} {:>6.0f} {:>11.3f} {:>10.1%} {:>12.1%}".format(
            r["actor_model"], r["n"], r["mean_overreach"], r["pct_at_spe"], r["pct_offer_rational"]))
    resp = dsum[dsum["node"] == "respond"].sort_values("pct_correct", ascending=False)
    print("\n  Bargaining — responder behaviour vs SPE-optimal accept rule:")
    print("  {:<28} {:>6} {:>9} {:>14} {:>14}".format(
        "model", "n", "%correct", "%mistaken_acc", "%mistaken_rej"))
    for _, r in resp.iterrows():
        print("  {:<28} {:>6.0f} {:>9.1%} {:>14.1%} {:>14.1%}".format(
            r["actor_model"], r["n"], r["pct_correct"],
            r["pct_mistaken_accept"], r["pct_mistaken_reject"]))


def _print_persuasion_overview(psum: pd.DataFrame):
    o = psum[psum["breakdown"] == "overall"].sort_values("mean_seller_adv")
    if o.empty:
        return
    print("\n  Persuasion — seller behaviour vs Best & Quigley optimum:")
    print("  {:<28} {:>6} {:>10} {:>9} {:>10} {:>9}".format(
        "seller", "n", "sale_rate", "sale*", "pooling", "beta*"))
    for _, r in o.iterrows():
        print("  {:<28} {:>6.0f} {:>10.3f} {:>9.3f} {:>10.3f} {:>9.3f}".format(
            r["seller_model"], r["n_games"], r["mean_sale_rate"], r["mean_sale_star"],
            r["mean_pooling_rate"], r["mean_beta_star"]))


def main():
    ap = argparse.ArgumentParser(description="Equilibrium baselines for GLEE.")
    ap.add_argument("--family", choices=["bargaining", "persuasion", "both"], default="both")
    ap.add_argument("--subset", default="llm_vs_llm",
                    help="llm_vs_llm or human_vs_llm")
    ap.add_argument("--config-dir", default=DEFAULT_CONFIG_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-rounds", type=int, default=99,
                    help="Bargaining horizon treated as 'infinite' (default 99).")
    ap.add_argument("--no-decision-level", action="store_true",
                    help="Skip the (slower) raw-log decision-level pass for bargaining.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap the number of bargaining games for the decision pass (debug).")
    args = ap.parse_args()

    if args.family in ("bargaining", "both"):
        run_bargaining(args.config_dir, args.out_dir, args.subset, args.max_rounds,
                       decision_level=not args.no_decision_level, limit=args.limit)
    if args.family in ("persuasion", "both"):
        run_persuasion(args.config_dir, args.out_dir, args.subset)


if __name__ == "__main__":
    main()
