"""Tests for equilibrium formulas, LLMPlayer, outcome metrics, SPE scoring, regressions, and meta-game."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from glee_sdk import (
    HeuristicAgent,
    INFINITE_HORIZON,
    LLMPlayer,
    SimpleAgent,
    fit_controlled_regression,
    play_game,
    run_schedule,
    score_equilibrium,
    score_outcomes,
    solve_metagame,
    summarize_outcomes,
)
from helpers import BestQuigleyAgent, RubinsteinSPEAgent

from glee_sdk.metrics.equilibrium import (
    best_quigley_equilibrium,
    finite_horizon_spe_share,
    rubinstein_spe_shares,
)


def test_rubinstein_spe_oracle_interior_boundary_and_finite_backward_induction():
    spe = RubinsteinSPEAgent()

    # 1. Interior infinite-horizon (delta_1=0.9, delta_2=0.8 -> p* = 0.2 / 0.28 = 5/7):
    cfg_int = {
        "delta_1": 0.9,
        "delta_2": 0.8,
        "money_to_divide": 10_000,
        "max_rounds": INFINITE_HORIZON,
        "complete_information": True,
        "messages_allowed": False,
    }
    rec_int = play_game(cfg_int, player_1=spe, player_2=spe, seed=1)
    assert rec_int.status == "completed"
    assert rec_int.result["agreed_round"] == 1
    eq_int = score_equilibrium(rec_int)
    assert eq_int["regime"] == "interior"
    assert eq_int["proposal_at_spe_0_5pct_rate"] == 1.0
    assert eq_int["responder_correct_rate"] == 1.0
    assert abs(rec_int.outcomes["alice_self_gain"] - 5 / 7) < 1e-3

    # 2. Boundary (delta_1=0.9, delta_2=1.0 -> impatient Alice concedes 100% to patient Bob):
    cfg_bnd = {**cfg_int, "delta_1": 0.9, "delta_2": 1.0, "money_to_divide": 1_000_000}
    rec_bnd = play_game(cfg_bnd, player_1=spe, player_2=spe, seed=2)
    assert rec_bnd.result["agreed_round"] == 1
    assert rec_bnd.payoffs == {"player_1": 0.0, "player_2": 1_000_000.0}
    assert rec_bnd.efficiency == 1.0
    assert rec_bnd.fairness == 0.0
    eq_bnd = score_equilibrium(rec_bnd)
    assert eq_bnd["regime"] == "boundary"
    assert eq_bnd["proposal_at_spe_0_5pct_rate"] == 1.0

    # 3. Finite horizon T=12 (backward induction diverges substantially from stationary share):
    cfg_fin = {**cfg_int, "delta_1": 0.95, "delta_2": 0.95, "max_rounds": 12}
    s_fin, _ = finite_horizon_spe_share("player_1", 12, 0.95, 0.95)
    s_inf = rubinstein_spe_shares(0.95, 0.95)[0]
    assert abs(s_inf - s_fin) > 0.25  # ~27.7 percentage points difference!

    rec_fin = play_game(cfg_fin, player_1=spe, player_2=spe, seed=3)
    eq_fin = score_equilibrium(rec_fin)
    assert eq_fin["regime"] == "finite_known"
    assert eq_fin["proposal_at_spe_0_5pct_rate"] == 1.0
    assert eq_fin["responder_correct_rate"] == 1.0


def test_best_quigley_persuasion_equilibrium_and_scorer():
    beta_s, sale_s = best_quigley_equilibrium(p=1 / 3, v_factor=1.5, c_factor=0.0)
    assert abs(beta_s - 0.25) < 1e-6
    assert abs(sale_s - 0.50) < 1e-6

    cfg = {
        "p": 0.5,
        "v": 1.5,
        "c": 0.0,
        "product_price": 100,
        "total_rounds": 20,
        "is_seller_know_cv": True,
        "seller_message_type": "binary",
        "is_myopic": True,
    }
    # Here beta* = (0.5 * 0.5) / 0.5 = 0.5, s* = 0.75
    rec = play_game(cfg, player_1=BestQuigleyAgent(seed=10), player_2=BestQuigleyAgent(seed=11), seed=12)
    eq = score_equilibrium(rec)
    assert eq["applicable"] is True
    assert abs(eq["beta_star"] - 0.5) < 1e-6
    assert abs(eq["sale_rate_star"] - 0.75) < 1e-6
    assert eq["observed_high_recommend_rate"] == 1.0


def test_negotiation_outcomes_cases():
    # Efficient no-trade when seller_value >= buyer_value:
    cfg_notrade = {
        "seller_value": 1.2,
        "buyer_value": 0.8,
        "product_price_order": 1000,
        "max_rounds": 1,
        "complete_information": True,
        "messages_allowed": False,
    }
    out_nt = score_outcomes("negotiation", cfg_notrade, {"outcome": "no_deal", "player_1_payoff": 0, "player_2_payoff": 0})
    assert out_nt["efficiency"] == 1.0
    assert out_nt["fairness"] == 1.0

    # Efficient trade at midpoint when seller_value < buyer_value:
    cfg_trade = {**cfg_notrade, "seller_value": 0.8, "buyer_value": 1.2}
    out_tr = score_outcomes(
        "negotiation",
        cfg_trade,
        {"outcome": "agreement", "agreed_price": 1000, "player_1_payoff": 200, "player_2_payoff": 200},
    )
    assert out_tr["efficiency"] == 1.0
    assert out_tr["fairness"] == 1.0
    assert abs(out_tr["alice_self_gain"] - 0.2) < 1e-6
    assert abs(out_tr["bob_self_gain"] - 0.2) < 1e-6


def test_llm_player_thinking_tags_self_correction_and_fallback():
    calls = []

    def fake_completion(messages, **kwargs):
        calls.append((list(messages), dict(kwargs)))
        if len(calls) == 1:
            # First call returns unparseable / invalid sum -> triggers self-correction retry!
            content = "<think>Initial miscalculation</think>```json\n{\"alice_gain\": 10, \"bob_gain\": 10}\n```"
        else:
            content = "<think>Corrected Rubinstein split</think>\n```json\n{\"alice_gain\": 600, \"bob_gain\": 400}\n```"
        msg = SimpleNamespace(content=content, reasoning_content=None, thinking_blocks=None)
        usage = SimpleNamespace(
            prompt_tokens=120,
            completion_tokens=45,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    llm_alice = LLMPlayer(
        "gemini/gemini-2.5-flash",
        thinking_budget=512,
        max_retries=2,
        completion_fn=fake_completion,
    )
    cfg = {
        "delta_1": 0.9,
        "delta_2": 0.9,
        "money_to_divide": 1000,
        "max_rounds": 12,
        "complete_information": True,
        "messages_allowed": False,
    }
    rec = play_game(cfg, player_1=llm_alice, player_2=SimpleAgent(), seed=7)
    assert rec.status == "completed"
    assert calls[0][1]["thinking"] == {"type": "enabled", "budget_tokens": 512}

    ev0 = rec.events[0]
    assert ev0.move_source == "llm"
    assert ev0.retry_count == 1
    assert ev0.reasoning_trace == "Corrected Rubinstein split"
    assert ev0.input_tokens == 240
    assert ev0.reasoning_tokens == 60
    assert rec.has_fallback_moves is False
    assert rec.included_in_main_analysis is True

    # Verify fallback marks has_fallback_moves=True and included_in_main_analysis=False:
    broken_llm = LLMPlayer(
        "openai/gpt-4o",
        max_retries=1,
        completion_fn=lambda messages, **kw: (_ for _ in ()).throw(RuntimeError("API down")),
    )
    rec_fb = play_game(cfg, player_1=broken_llm, player_2=SimpleAgent(), seed=8)
    assert rec_fb.has_fallback_moves is True
    assert rec_fb.included_in_main_analysis is False
    assert "fallback_move_used" in rec_fb.exclusion_reasons


def test_controlled_regression_and_metagame_solver():
    recs = run_schedule(
        [RubinsteinSPEAgent("spe"), SimpleAgent("simple"), HeuristicAgent("heur")],
        game_families=["bargaining"],
        preset="paper",
        configs_per_pair=6,
        seed=99,
    )
    summary = summarize_outcomes(recs)
    assert summary["games"] == 9 * 6
    assert 0.0 <= summary["mean_efficiency"] <= 1.0

    rows = [r.to_game_row() for r in recs]
    reg_df = fit_controlled_regression(
        rows,
        family="bargaining",
        metric="player_1_self_gain",
        reference_agent="simple",
    )
    assert set(reg_df["agent"]) == {"spe", "simple", "heur"}
    assert float(reg_df.loc[reg_df["agent"] == "simple", "coef"].iloc[0]) == 0.0

    mg = solve_metagame(rows, family="bargaining", n_bootstrap=20, seed=11)
    assert mg["alice_payoff_matrix"].shape == (3, 3)
    assert isinstance(mg["pure_equilibria"], list)


def test_negotiation_fairness_is_clipped_to_unit_interval():
    cfg = {"seller_value": 0.8, "buyer_value": 1.2, "product_price_order": 100,
           "max_rounds": 10, "complete_information": True, "messages_allowed": False}
    # p_f = 100; a price of 250 gives 1 - 4 * 1.5^2 = -8 before clipping:
    out = score_outcomes("negotiation", cfg, {"outcome": "agreement", "agreed_price": 250.0})
    assert out["fairness"] == 0.0
    assert out["alice_self_gain"] == pytest.approx(1.7)  # self-gain is not clipped
