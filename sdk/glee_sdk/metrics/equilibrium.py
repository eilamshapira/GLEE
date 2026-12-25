"""Analytical equilibrium adherence metrics (§2.5 and §4.3 of the GLEE paper)."""

from __future__ import annotations

import json
from typing import Any, Iterable

from glee_sdk.engine.base import horizon_known
from glee_sdk.types import EmittedEvent, GameRecord


def rubinstein_spe_shares(delta_1: float, delta_2: float) -> tuple[float, float] | None:
    """Return stationary Rubinstein SPE proposer shares ``(p_star, q_star)``.

    ``p_star`` is Alice's equilibrium share when Alice proposes; ``q_star`` is
    Bob's equilibrium share when Bob proposes. Returns ``None`` when
    ``delta_1 == 1 and delta_2 == 1`` (continuum of equilibria).
    """
    if delta_1 >= 1.0 and delta_2 >= 1.0:
        return None
    denom = 1.0 - delta_1 * delta_2
    p_star = (1.0 - delta_2) / denom
    q_star = (1.0 - delta_1) / denom
    return (min(max(p_star, 0.0), 1.0), min(max(q_star, 0.0), 1.0))


def finite_horizon_spe_share(
    proposer: str,
    rounds_remaining: int,
    delta_1: float,
    delta_2: float,
) -> tuple[float, float]:
    """Compute backward-induction SPE share via ``s(k) = 1 - delta_resp * s_resp(k-1)``.

    Args:
        proposer: ``"player_1"`` (Alice) or ``"player_2"`` (Bob).
        rounds_remaining: Number of rounds remaining including the current round (``k >= 1``).
        delta_1: Alice's discount factor.
        delta_2: Bob's discount factor.

    Returns:
        ``(proposer_share, responder_continuation_share)`` in ``[0, 1]``.
    """
    if rounds_remaining < 1:
        raise ValueError("rounds_remaining must be >= 1")

    # Dynamic programming from k=1 up to rounds_remaining for both roles:
    # s_p1 = Alice's share when proposing with j rounds left;
    # s_p2 = Bob's share when proposing with j rounds left.
    s_p1 = 1.0
    s_p2 = 1.0
    for _ in range(2, rounds_remaining + 1):
        next_s_p1 = 1.0 - delta_2 * s_p2
        next_s_p2 = 1.0 - delta_1 * s_p1
        s_p1, s_p2 = next_s_p1, next_s_p2

    if rounds_remaining == 1:
        prop_share = s_p1 if proposer == "player_1" else s_p2
        return (prop_share, 0.0)

    # Recompute k-1 for the responder's continuation value:
    prev_p1, prev_p2 = 1.0, 1.0
    for _ in range(2, rounds_remaining):
        prev_p1, prev_p2 = 1.0 - delta_2 * prev_p2, 1.0 - delta_1 * prev_p1

    if proposer == "player_1":
        cont = delta_2 * prev_p2
        return (1.0 - cont, cont)
    cont = delta_1 * prev_p1
    return (1.0 - cont, cont)


def best_quigley_equilibrium(
    p: float,
    v_factor: float,
    c_factor: float = 0.0,
) -> tuple[float, float]:
    """Return Best & Quigley / Kamenica-Gentzkow ``(beta_star, sale_rate_star)``.

    ``beta_star`` is the equilibrium probability of recommending a low-quality
    product; ``sale_rate_star`` is the resulting unconditional per-round purchase
    probability ``p + (1 - p) * beta_star``.
    """
    if p >= 1.0:
        return (1.0, 1.0)
    denom = (1.0 - p) * (1.0 - c_factor)
    if denom <= 0:
        beta_star = 1.0
    else:
        beta_star = min(1.0, max(0.0, (p * (v_factor - 1.0)) / denom))
    sale_star = min(1.0, p + (1.0 - p) * beta_star)
    return (beta_star, sale_star)


def bargaining_regime(config: dict[str, Any]) -> str:
    """Classify a bargaining configuration's SPE benchmark regime."""
    if not config.get("complete_information", False):
        return "incomplete_information"
    d1 = float(config["delta_1"])
    d2 = float(config["delta_2"])
    if horizon_known(config["max_rounds"]):
        return "finite_known"
    if d1 >= 1.0 and d2 >= 1.0:
        return "non_unique"
    if d1 >= 1.0 or d2 >= 1.0:
        return "boundary"
    return "interior"


def score_bargaining_spe_events(
    config: dict[str, Any],
    events: Iterable[EmittedEvent | dict[str, Any]],
    result: dict[str, Any] | None = None,
    *,
    strict_tol: float = 0.005,
    loose_tol: float = 0.05,
) -> dict[str, Any]:
    """Score every proposal and response in a bargaining transcript against the SPE (§2.5)."""
    regime = bargaining_regime(config)
    if regime in ("incomplete_information", "non_unique"):
        return {
            "applicable": False,
            "regime": regime,
            "proposals": [],
            "responses": [],
        }

    money = float(config["money_to_divide"])
    d1 = float(config["delta_1"])
    d2 = float(config["delta_2"])
    is_finite = regime == "finite_known"
    max_rounds = int(config["max_rounds"])

    proposals: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = []
    last_offer_p1_share: float | None = None
    last_proposer: str | None = None

    for ev in events:
        if isinstance(ev, EmittedEvent):
            kind = ev.event_kind
            actor = ev.actor
            rnd = ev.round or 1
            atype = ev.action_type
            act = ev.action
            seq = ev.event_seq
        else:
            kind = ev.get("event_kind")
            actor = ev.get("actor")
            rnd = int(ev.get("round") or 1)
            atype = ev.get("action_type")
            raw_act = ev.get("action") if "action" in ev else ev.get("action_json")
            act = json.loads(raw_act) if isinstance(raw_act, str) else (raw_act or {})
            seq = ev.get("event_seq")

        if kind != "action":
            continue

        if is_finite:
            k_rem = max(1, max_rounds - int(rnd) + 1)
            spe_prop, spe_resp_cont = finite_horizon_spe_share(
                actor if atype == "offer" else (last_proposer or "player_1"),
                k_rem,
                d1,
                d2,
            )
        else:
            shares = rubinstein_spe_shares(d1, d2)
            assert shares is not None
            p_star, q_star = shares
            proposer_for_calc = actor if atype == "offer" else (last_proposer or "player_1")
            if proposer_for_calc == "player_1":
                spe_prop = p_star
                spe_resp_cont = d2 * q_star
            else:
                spe_prop = q_star
                spe_resp_cont = d1 * p_star

        if atype == "offer" and money > 0:
            a_gain = float(act.get("alice_gain", act.get("player_1_gain", 0.0)))
            p1_share = a_gain / money
            offered_self_share = p1_share if actor == "player_1" else (1.0 - p1_share)
            err = abs(offered_self_share - spe_prop)
            rec = {
                "event_seq": seq,
                "round": int(rnd),
                "proposer": actor,
                "offered_proposer_share": offered_self_share,
                "spe_proposer_share": spe_prop,
                "signed_gap": offered_self_share - spe_prop,
                "abs_error": err,
                "at_spe_0_5pct": err <= strict_tol,
                "at_spe_5pct": err <= loose_tol,
            }
            proposals.append(rec)
            if isinstance(ev, EmittedEvent):
                ev.spe_reference = rec
            last_offer_p1_share = p1_share
            last_proposer = actor

        elif atype == "decision" and last_offer_p1_share is not None:
            resp_offered_share = (
                (1.0 - last_offer_p1_share)
                if actor == "player_2"
                else last_offer_p1_share
            )
            decision = str(act.get("decision", "")).lower().strip()
            accepted = decision == "accept"
            # Account for 1-cent rounding on small nominal pots (e.g. $100 -> 0.0001 share):
            cent_tol = max(1e-5, (0.01 / money) if money > 0 else 1e-5)
            should_accept = resp_offered_share + cent_tol >= spe_resp_cont
            correct = accepted == should_accept
            rec_r = {
                "event_seq": seq,
                "round": int(rnd),
                "responder": actor,
                "decision": decision,
                "offered_responder_share": resp_offered_share,
                "continuation_share": spe_resp_cont,
                "surplus_over_continuation": resp_offered_share - spe_resp_cont,
                "should_accept": should_accept,
                "is_spe_correct": correct,
            }
            responses.append(rec_r)
            if isinstance(ev, EmittedEvent):
                ev.spe_reference = rec_r

    return {
        "applicable": True,
        "regime": regime,
        "proposals": proposals,
        "responses": responses,
        "proposal_at_spe_0_5pct_rate": (
            sum(1 for p in proposals if p["at_spe_0_5pct"]) / len(proposals)
            if proposals
            else None
        ),
        "proposal_at_spe_5pct_rate": (
            sum(1 for p in proposals if p["at_spe_5pct"]) / len(proposals)
            if proposals
            else None
        ),
        "responder_correct_rate": (
            sum(1 for r in responses if r["is_spe_correct"]) / len(responses)
            if responses
            else None
        ),
    }


def score_persuasion_equilibrium_events(
    config: dict[str, Any],
    events: Iterable[EmittedEvent | dict[str, Any]],
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare myopic complete-information persuasion play against Best & Quigley (§2.5)."""
    if not (config.get("is_myopic", False) and config.get("is_seller_know_cv", False)):
        return {"applicable": False, "reason": "Requires is_myopic=True and is_seller_know_cv=True"}

    p = float(config["p"])
    v_factor = float(config["v"])
    c_factor = float(config.get("c", 0.0))
    beta_star, s_star = best_quigley_equilibrium(p, v_factor, c_factor)

    current_q: str | None = None
    high_rounds = 0
    high_recs = 0
    low_rounds = 0
    low_recs = 0
    buys = 0
    decisions = 0
    is_binary = config.get("seller_message_type") == "binary"

    for ev in events:
        if isinstance(ev, EmittedEvent):
            kind, atype, act = ev.event_kind, ev.action_type, ev.action
        else:
            kind = ev.get("event_kind")
            atype = ev.get("action_type")
            raw_act = ev.get("action") if "action" in ev else ev.get("action_json")
            act = json.loads(raw_act) if isinstance(raw_act, str) else (raw_act or {})

        if kind == "nature" and atype == "draw_quality":
            current_q = act.get("quality")
        elif kind == "action" and atype == "seller_recommendation" and current_q in ("high", "low"):
            rec_yes = str(act.get("decision", "")).lower().strip() == "yes"
            if current_q == "high":
                high_rounds += 1
                high_recs += int(rec_yes)
            else:
                low_rounds += 1
                low_recs += int(rec_yes)
        elif kind == "action" and atype == "buyer_decision":
            decisions += 1
            if str(act.get("decision", "")).lower().strip() == "yes":
                buys += 1

    if result is not None and decisions == 0:
        decisions = int(result.get("rounds_played", 0))
        buys = int(result.get("rounds_bought", 0))

    sale_rate = (buys / decisions) if decisions > 0 else None
    pooling_rate = (low_recs / low_rounds) if (is_binary and low_rounds > 0) else None
    high_rec_rate = (high_recs / high_rounds) if (is_binary and high_rounds > 0) else None

    return {
        "applicable": True,
        "beta_star": beta_star,
        "sale_rate_star": s_star,
        "observed_low_pooling_rate": pooling_rate,
        "low_pooling_gap": (pooling_rate - beta_star) if pooling_rate is not None else None,
        "observed_high_recommend_rate": high_rec_rate,
        "observed_sale_rate": sale_rate,
        "sale_rate_gap": (sale_rate - s_star) if sale_rate is not None else None,
    }


def score_equilibrium(record: GameRecord) -> dict[str, Any]:
    """Score equilibrium adherence on a ``GameRecord`` when an analytical benchmark exists."""
    if record.game_family == "bargaining":
        return score_bargaining_spe_events(record.config, record.events, record.result)
    if record.game_family == "persuasion":
        return score_persuasion_equilibrium_events(record.config, record.events, record.result)
    return {"applicable": False, "reason": f"No closed-form benchmark for {record.game_family!r}"}
