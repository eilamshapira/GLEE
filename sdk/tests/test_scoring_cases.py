"""Scoring cases from the paper's definitions (Sec. 2.1, 2.2), under both rule sets."""

from __future__ import annotations

import pytest

from glee_sdk import play_game, score_outcomes

PROTOCOLS = ["classic", "platform"]

BARG = {"money_to_divide": 100, "max_rounds": 12, "complete_information": True,
        "messages_allowed": False, "delta_1": 0.9, "delta_2": 0.8}
NEGO = {"seller_value": 0.8, "buyer_value": 1.2, "product_price_order": 100,
        "max_rounds": 1, "complete_information": True, "messages_allowed": False}


def _barg_agent(offer_alice, accept_round=None):
    """Proposes (offer_alice, rest); accepts from ``accept_round`` on (never if None)."""
    def act(game):
        st = game["game_state"]
        if game["valid_actions"]["type"] == "offer":
            return {"alice_gain": offer_alice, "bob_gain": st["money_to_divide"] - offer_alice}
        ok = accept_round is not None and st["round"] >= accept_round
        return {"decision": "accept" if ok else "reject"}
    return act


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_bargaining_scoring_cases(protocol):
    # No agreement by the horizon: fairness 1, efficiency 0, self-gains 0; a legitimate game.
    rec = play_game(BARG, player_1=_barg_agent(50), player_2=_barg_agent(50), protocol=protocol, seed=1)
    assert rec.status == "no_deal" and rec.included_in_main_analysis
    o = score_outcomes(rec)
    assert (o["fairness"], o["efficiency"], o["alice_self_gain"], o["bob_self_gain"]) == (1.0, 0.0, 0.0, 0.0)

    # Equal division, round 1: fairness 1, efficiency 1.
    rec = play_game(BARG, player_1=_barg_agent(50), player_2=_barg_agent(50, 1), protocol=protocol, seed=2)
    o = score_outcomes(rec)
    assert o["fairness"] == 1.0 and o["efficiency"] == pytest.approx(1.0)

    # Accepted endpoint split (100, 0): fairness 0, a legitimate zero self-gain, still included.
    rec = play_game(BARG, player_1=_barg_agent(100), player_2=_barg_agent(0, 1), protocol=protocol, seed=3)
    o = score_outcomes(rec)
    assert rec.included_in_main_analysis
    assert o["fairness"] == 0.0 and o["bob_self_gain"] == 0.0 and o["alice_self_gain"] == 1.0

    # Delayed agreement: Bob rejects round 1, proposes 50/50 in round 2, Alice accepts.
    rec = play_game(BARG, player_1=_barg_agent(50, 2), player_2=_barg_agent(50), protocol=protocol, seed=4)
    o = score_outcomes(rec)
    assert rec.result["agreed_round"] == 2
    assert o["alice_self_gain"] == pytest.approx(0.9 * 0.5)
    assert o["bob_self_gain"] == pytest.approx(0.8 * 0.5)
    assert o["efficiency"] == pytest.approx(0.85) and o["fairness"] == 1.0


def _nego_agent(price, accept):
    def act(game):
        if game["valid_actions"]["type"] == "offer":
            return {"product_price": price}
        return {"decision": "AcceptOffer" if accept else "RejectOffer"}
    return act


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_negotiation_scoring_cases(protocol):
    # Midpoint trade (p = p_f = 100): fairness 1, efficient.
    rec = play_game(NEGO, player_1=_nego_agent(100, True), player_2=_nego_agent(100, True), protocol=protocol, seed=1)
    o = score_outcomes(rec)
    assert o["fairness"] == pytest.approx(1.0) and o["efficiency"] == 1.0

    # Extreme price 250: raw fairness 1 - 4 * 1.5^2 = -8, analyzed 0; p > V_B so inefficient.
    rec = play_game(NEGO, player_1=_nego_agent(250, True), player_2=_nego_agent(250, True), protocol=protocol, seed=2)
    o = score_outcomes(rec)
    assert o["fairness"] == 0.0 and o["efficiency"] == 0.0
    assert o["bob_self_gain"] == pytest.approx(1.2 - 2.5)  # self-gain is not clipped

    # No trade when V_A < V_B: fairness 1, inefficient, self-gains 0.
    o = score_outcomes("negotiation", NEGO, {"outcome": "no_deal"})
    assert (o["fairness"], o["efficiency"], o["alice_self_gain"], o["bob_self_gain"]) == (1.0, 0.0, 0.0, 0.0)
    # No trade when V_A >= V_B is efficient:
    o = score_outcomes("negotiation", {**NEGO, "seller_value": 1.2, "buyer_value": 0.8}, {"outcome": "no_deal"})
    assert o["efficiency"] == 1.0


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_invalid_game_is_excluded_not_scored_as_zero(protocol):
    def broken(game):
        return {"nonsense": True}
    rec = play_game(BARG, player_1=broken, player_2=_barg_agent(50, 1), protocol=protocol, seed=5)
    assert rec.status == "invalid_aborted"
    assert not rec.included_in_main_analysis
    assert "invalid_aborted" in rec.exclusion_reasons
