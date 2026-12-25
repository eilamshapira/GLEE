"""Tests for all 1,320 configurations, privacy invariants, protocols, myopic persuasion, and framing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from glee_sdk import (
    BargainingEngine,
    INFINITE_HORIZON,
    MAX_MESSAGE_LEN,
    NegotiationEngine,
    PersuasionEngine,
    all_configs,
    get_engine,
    play_game,
)
from glee_sdk.agents import HeuristicAgent
from glee_sdk.engine.base import RANDOM_STOP_FROM, draw_hidden_horizon

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"


class _ScriptedRng:
    def __init__(self, values):
        self._values = list(values)

    def random(self):
        return self._values.pop(0)


@pytest.mark.parametrize("family", ("bargaining", "negotiation", "persuasion"))
def test_every_single_one_of_1320_paper_configs_initializes_and_renders(family):
    eng = get_engine(family)
    cfgs = all_configs(family, preset="paper")
    for cfg in cfgs:
        state = eng.create_initial_state(cfg)
        assert eng.is_game_over(state) is False
        for seat in ("player_1", "player_2"):
            view = eng.get_player_view(state, seat)
            pcfg = eng.get_player_config(cfg, seat)
            acts = eng.get_valid_actions(state, seat)
            prompt = eng.generate_prompt(state, seat)
            assert isinstance(view, dict)
            assert isinstance(pcfg, dict)
            assert "type" in acts
            assert len(prompt) > 20


def test_myopic_persuasion_buyer_observes_sufficient_statistics_only():
    cfg = {
        "p": 0.5,
        "v": 2.0,
        "c": 0.0,
        "product_price": 1000,
        "total_rounds": 4,
        "is_seller_know_cv": True,
        "seller_message_type": "binary",
        "is_myopic": True,
    }
    st = PersuasionEngine.create_initial_state(cfg)
    st["qualities"] = ["high", "low", "low", "high"]
    st["current_quality"] = "high"

    # Round 1: buy high quality
    st = PersuasionEngine.apply_move(st, "player_1", {"decision": "yes"})
    st = PersuasionEngine.apply_move(st, "player_2", {"decision": "yes"})
    # Round 2: buy low quality
    st = PersuasionEngine.apply_move(st, "player_1", {"decision": "yes"})
    st = PersuasionEngine.apply_move(st, "player_2", {"decision": "yes"})
    # Round 3: pass low quality
    st = PersuasionEngine.apply_move(st, "player_1", {"decision": "no"})
    st = PersuasionEngine.apply_move(st, "player_2", {"decision": "no"})

    # In Round 4, check buyer view & prompt:
    st = PersuasionEngine.apply_move(st, "player_1", {"decision": "yes"})
    buyer_view = PersuasionEngine.get_player_view(st, "player_2")
    assert "history" not in buyer_view
    assert "buyer_total_payoff" not in buyer_view
    assert "qualities" not in buyer_view
    assert "current_quality" not in buyer_view

    stats = buyer_view["past_statistics"]
    assert stats["rounds_elapsed"] == 3
    assert stats["bought_count"] == 2
    assert stats["bought_low_count"] == 1
    assert abs(stats["buy_rate"] - 2 / 3) < 1e-5
    assert abs(stats["bought_low_quality_rate"] - 1 / 3) < 1e-5

    buyer_prompt = PersuasionEngine.generate_prompt(st, "player_2")
    assert "66.7%" in buyer_prompt
    assert "33.3%" in buyer_prompt
    assert "this round alone" in buyer_prompt

    # Seller still observes round-by-round history:
    seller_view = PersuasionEngine.get_player_view(st, "player_1")
    assert len(seller_view["history"]) == 3


def test_persuasion_privacy_guards_long_living():
    cfg = {
        "p": 0.5,
        "v": 2.0,
        "c": 0.0,
        "product_price": 1000,
        "total_rounds": 2,
        "is_seller_know_cv": False,
        "seller_message_type": "text",
        "is_myopic": False,
    }
    st = PersuasionEngine.create_initial_state(cfg)
    st["qualities"] = ["high", "low"]
    st["current_quality"] = "high"

    # Round 1 passed -> buyer must NOT learn quality of round 1!
    st = PersuasionEngine.apply_move(st, "player_1", {"message": "Buy it"})
    st = PersuasionEngine.apply_move(st, "player_2", {"decision": "no"})
    b_view = PersuasionEngine.get_player_view(st, "player_2")
    assert "quality" not in b_view["history"][0]

    # Round 2 bought -> buyer learns round 2 quality, seller without cv never sees buyer_payoff:
    st = PersuasionEngine.apply_move(st, "player_1", {"message": "Buy again"})
    st = PersuasionEngine.apply_move(st, "player_2", {"decision": "yes"})
    assert st["phase"] == "completed"

    b_final = PersuasionEngine.get_player_view(st, "player_2")
    assert "passed_high" not in b_final["result"]
    assert "passed_low" not in b_final["result"]

    s_final = PersuasionEngine.get_player_view(st, "player_1")
    assert "v" not in s_final and "u" not in s_final
    assert "buyer_total_payoff" not in s_final
    assert all("buyer_payoff" not in h for h in s_final["history"])


def test_protocol_platform_vs_classic_differences():
    b_cfg = {
        "delta_1": 0.9,
        "delta_2": 0.9,
        "money_to_divide": 1000,
        "max_rounds": INFINITE_HORIZON,
        "complete_information": True,
        "messages_allowed": False,
    }
    # platform allows walkaway and uses geometric stop draw:
    st_comp, _ = BargainingEngine.init_game(
        b_cfg, rng=_ScriptedRng([0.9, 0.1]), protocol="platform"
    )
    assert st_comp["max_rounds"] == RANDOM_STOP_FROM + 1
    st_comp = BargainingEngine.apply_move(st_comp, "player_1", {"alice_gain": 500, "bob_gain": 500})
    assert BargainingEngine.validate_move(st_comp, "player_2", {"decision": "walkaway"})[0] is True

    # classic rejects walkaway and pins hidden horizon to 99:
    st_paper, _ = BargainingEngine.init_game(b_cfg, protocol="classic")
    assert st_paper["max_rounds"] == 99
    st_paper = BargainingEngine.apply_move(st_paper, "player_1", {"alice_gain": 500, "bob_gain": 500})
    assert BargainingEngine.validate_move(st_paper, "player_2", {"decision": "walkaway"})[0] is False
    assert "walkaway" not in BargainingEngine.generate_prompt(st_paper, "player_2")

    # Negotiation classic uses two-step RejectOffer -> offer and SellToJhon / BuyFromJhon:
    n_cfg = {
        "seller_value": 0.8,
        "buyer_value": 1.2,
        "product_price_order": 1000,
        "max_rounds": 10,
        "complete_information": True,
        "messages_allowed": False,
    }
    nst, _ = NegotiationEngine.init_game(n_cfg, protocol="classic")
    nst = NegotiationEngine.apply_move(nst, "player_1", {"product_price": 1100})
    # RejectOffer without product_price is valid in classic and switches to player_2 offer phase:
    ok, err = NegotiationEngine.validate_move(nst, "player_2", {"decision": "RejectOffer"})
    assert ok, err
    nst2 = NegotiationEngine.apply_move(nst, "player_2", {"decision": "RejectOffer"})
    assert nst2["phase"] == "offer" and nst2["current_player"] == "player_2" and nst2["round"] == 2

    # Outside option label in classic:
    assert NegotiationEngine.validate_move(nst, "player_2", {"decision": "BuyFromJhon"})[0] is True


def test_naturalistic_framing_runs_end_to_end_across_all_families():
    h = HeuristicAgent()
    for fam in ("bargaining", "negotiation", "persuasion"):
        cfg = all_configs(fam, preset="paper")[0]
        rec = play_game(
            cfg,
            player_1=h,
            player_2=h,
            game_family=fam,
            framing="naturalistic_business",
            seed=11,
        )
        assert rec.status in ("completed", "no_deal", "walkaway")
        first_action_ev = next(e for e in rec.events if e.event_kind == "action")
        assert first_action_ev.prompt_rendered is not None
        assert "Rubinstein" not in first_action_ev.prompt_rendered
        assert "Let's play a game" not in first_action_ev.prompt_rendered


def test_validation_hardening_edges():
    b_cfg = all_configs("bargaining")[0]
    st = BargainingEngine.create_initial_state(b_cfg)
    for bad in ("nan", "inf", "-inf", None, [100]):
        assert BargainingEngine.validate_move(st, "player_1", {"alice_gain": bad, "bob_gain": 0})[0] is False
    assert (
        BargainingEngine.validate_move(
            st,
            "player_1",
            {"alice_gain": 50, "bob_gain": 50, "message": "x" * (MAX_MESSAGE_LEN + 1)},
        )[0]
        is False
    )
    assert draw_hidden_horizon(_ScriptedRng([0.1])) == RANDOM_STOP_FROM


@pytest.mark.skipif(not BACKEND_DIR.is_dir(), reason="backend directory not present")
def test_engine_prompt_and_view_parity_with_competition_backend():
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    from app.games.engine.bargaining import BargainingEngine as BackBarg
    from app.games.engine.negotiation import NegotiationEngine as BackNeg
    from app.games.engine.persuasion import PersuasionEngine as BackPers

    pairs = [
        ("bargaining", BargainingEngine, BackBarg),
        ("negotiation", NegotiationEngine, BackNeg),
        ("persuasion", PersuasionEngine, BackPers),
    ]
    for fam, sdk_eng, back_eng in pairs:
        for cfg in all_configs(fam, preset="competition")[:12]:
            if fam == "persuasion":
                s_st = sdk_eng.create_initial_state(cfg, rng=_ScriptedRng([0.2, 0.8] * 10))
                b_st = back_eng.create_initial_state(cfg)
                b_st["qualities"] = list(s_st["qualities"])
                b_st["current_quality"] = s_st["current_quality"]
            else:
                s_st = sdk_eng.create_initial_state(cfg, rng=_ScriptedRng([0.1]))
                b_st = back_eng.create_initial_state(cfg)
                if not s_st["horizon_known"]:
                    b_st["max_rounds"] = s_st["max_rounds"]

            for seat in ("player_1", "player_2"):
                assert sdk_eng.get_player_view(s_st, seat) == back_eng.get_player_view(b_st, seat)
                assert sdk_eng.get_player_config(cfg, seat) == back_eng.get_player_config(cfg, seat)
                assert sdk_eng.get_valid_actions(s_st, seat) == back_eng.get_valid_actions(b_st, seat)
                assert sdk_eng.generate_prompt(s_st, seat) == back_eng.generate_prompt(b_st, seat)
