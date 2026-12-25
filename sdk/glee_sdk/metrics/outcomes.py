"""Outcome metrics (Efficiency, Fairness, and Self-Gain; §2 of the GLEE paper)."""

from __future__ import annotations

import json
from typing import Any, Iterable

from glee_sdk.registry import get_family
from glee_sdk.types import GameRecord


def bargaining_outcomes(
    config: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Compute efficiency, fairness, and normalized self-gains for bargaining (§2.1)."""
    money = float(config["money_to_divide"])
    d1 = float(config["delta_1"])
    d2 = float(config["delta_2"])
    outcome = str(result.get("outcome", ""))

    if outcome == "agreement" and money > 0:
        t_ev = int(result["agreed_round"])
        p1_nom = float(result["agreed_player_1_gain"])
        p_ev = p1_nom / money
        alice_sg = (d1 ** (t_ev - 1)) * p_ev
        bob_sg = (d2 ** (t_ev - 1)) * (1.0 - p_ev)
        efficiency = alice_sg + bob_sg
        fairness = 1.0 - 4.0 * ((p_ev - 0.5) ** 2)
    else:
        # Disagreement / walkaway / timeout: payoffs are (0, 0), efficiency 0, fairness 1.
        alice_sg = 0.0
        bob_sg = 0.0
        efficiency = 0.0
        fairness = 1.0

    return {
        "efficiency": float(efficiency),
        "fairness": float(fairness),
        "alice_self_gain": float(alice_sg),
        "bob_self_gain": float(bob_sg),
        "self_gains": {"player_1": float(alice_sg), "player_2": float(bob_sg)},
    }


def negotiation_outcomes(
    config: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Compute efficiency, fairness, and normalized self-gains for negotiation (§2.2).

    Efficiency is ``1`` when (a) ``V_A >= V_B`` and the product is not sold, or
    (b) the product is sold at a price beneficial for both players,
    ``V_A <= p <= V_B``; otherwise ``0``. Fairness ``1 - 4((p - p_f) / scale)^2`` is
    clipped to ``[0, 1]``: a price far from ``p_f`` would otherwise make it negative.
    """
    scale = float(config["product_price_order"])
    v_a = float(config["seller_value"]) * scale
    v_b = float(config["buyer_value"]) * scale
    outcome = str(result.get("outcome", ""))
    traded = outcome == "agreement" and "agreed_price" in result and scale > 0

    if traded:
        p_ev = float(result["agreed_price"])
        alice_sg = (p_ev - v_a) / scale
        bob_sg = (v_b - p_ev) / scale
        p_fair = (v_a + v_b) / 2.0
        fairness = min(1.0, max(0.0, 1.0 - 4.0 * (((p_ev - p_fair) / scale) ** 2)))
        efficiency = 1.0 if (v_a - 1e-6) <= p_ev <= (v_b + 1e-6) else 0.0
    else:
        alice_sg = 0.0
        bob_sg = 0.0
        fairness = 1.0
        efficiency = 1.0 if v_a >= v_b - 1e-9 else 0.0

    return {
        "efficiency": float(efficiency),
        "fairness": float(fairness),
        "alice_self_gain": float(alice_sg),
        "bob_self_gain": float(bob_sg),
        "self_gains": {"player_1": float(alice_sg), "player_2": float(bob_sg)},
    }


def persuasion_outcomes(
    config: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Compute efficiency, fairness, and normalized self-gains for persuasion (§2.3).

    The buyer's self-gain is ``(k_ev * (v - 1) - m_ev * (1 - c)) / T``, where
    ``m_ev`` is the number of low-quality rounds in which the buyer bought.
    """
    price = float(config["product_price"])
    total_rounds = int(config["total_rounds"])
    denom_scale = price * total_rounds

    k_ev = int(result.get("bought_high", 0))
    m_ev = int(result.get("bought_low", 0))
    passed_high = int(result.get("passed_high", 0))
    r_ev = int(result.get("passed_low", 0))
    n_ev = k_ev + passed_high
    low_total = m_ev + r_ev

    efficiency: float | None = (k_ev / n_ev) if n_ev > 0 else None
    fairness: float | None = (r_ev / low_total) if low_total > 0 else None

    v_factor = float(config["v"])
    c_factor = float(config.get("c", 0.0))

    if denom_scale > 0 and "player_1_payoff" in result and "player_2_payoff" in result:
        alice_sg = float(result["player_1_payoff"]) / denom_scale
        bob_sg = float(result["player_2_payoff"]) / denom_scale
    else:
        alice_sg = (k_ev + m_ev) / total_rounds if total_rounds > 0 else 0.0
        bob_sg = (
            (k_ev * (v_factor - 1.0) - m_ev * (1.0 - c_factor)) / total_rounds
            if total_rounds > 0
            else 0.0
        )

    return {
        "efficiency": efficiency,
        "fairness": fairness,
        "alice_self_gain": float(alice_sg),
        "bob_self_gain": float(bob_sg),
        "self_gains": {"player_1": float(alice_sg), "player_2": float(bob_sg)},
    }


def score_outcomes(
    record_or_family: GameRecord | dict[str, Any] | str,
    config: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute normalized GLEE outcome metrics for a completed game.

    Can be called either as ``score_outcomes(game_record)`` or as
    ``score_outcomes(game_family, config, result)``.
    """
    if isinstance(record_or_family, GameRecord):
        fam = record_or_family.game_family
        cfg = record_or_family.config
        res = record_or_family.result
    elif isinstance(record_or_family, dict) and config is None and result is None:
        if "efficiency" in record_or_family and "game_args_json" in record_or_family:
            fam = str(record_or_family["game_family"])
            cfg = (
                json.loads(record_or_family["game_args_json"])
                if isinstance(record_or_family["game_args_json"], str)
                else dict(record_or_family["game_args_json"])
            )
            detail = (
                json.loads(record_or_family["outcome_detail_json"])
                if isinstance(record_or_family.get("outcome_detail_json"), str)
                else dict(record_or_family.get("outcome_detail_json") or {})
            )
            res = {
                **detail,
                "player_1_payoff": record_or_family.get("player_1_payoff", 0.0),
                "player_2_payoff": record_or_family.get("player_2_payoff", 0.0),
            }
        else:
            raise ValueError("Unsupported dict shape passed to score_outcomes")
    else:
        if not isinstance(record_or_family, str) or config is None or result is None:
            raise TypeError("Provide either a GameRecord or (game_family, config, result)")
        fam = record_or_family
        cfg = config
        res = result

    if fam == "bargaining":
        return bargaining_outcomes(cfg, res)
    if fam == "negotiation":
        return negotiation_outcomes(cfg, res)
    if fam == "persuasion":
        return persuasion_outcomes(cfg, res)

    spec = get_family(fam)
    if spec.outcome_metrics is not None:
        return spec.outcome_metrics(cfg, res)

    payoffs = res.get("payoffs") or {}
    return {
        "efficiency": res.get("efficiency"),
        "fairness": res.get("fairness"),
        "self_gains": {str(k): float(v) for k, v in payoffs.items()},
    }


def summarize_outcomes(
    records: Iterable[GameRecord | dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate mean efficiency, fairness, and self-gains across an iterable of games."""
    effs: list[float] = []
    fairs: list[float] = []
    by_seat: dict[str, list[float]] = {}
    count = 0

    for item in records:
        count += 1
        scored = score_outcomes(item)
        if scored.get("efficiency") is not None:
            effs.append(float(scored["efficiency"]))
        if scored.get("fairness") is not None:
            fairs.append(float(scored["fairness"]))
        for seat, val in (scored.get("self_gains") or {}).items():
            if val is not None:
                by_seat.setdefault(seat, []).append(float(val))

    return {
        "games": count,
        "mean_efficiency": (sum(effs) / len(effs)) if effs else None,
        "mean_fairness": (sum(fairs) / len(fairs)) if fairs else None,
        "mean_self_gain_by_seat": {
            seat: sum(vals) / len(vals) for seat, vals in by_seat.items() if vals
        },
    }
