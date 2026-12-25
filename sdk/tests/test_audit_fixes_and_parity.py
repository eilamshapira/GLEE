"""Comprehensive regression tests for all SDK audit findings and full backend replay parity."""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

import glee_sdk
from helpers import BestQuigleyAgent, RandomValidAgent
from glee_sdk import (
    BargainingEngine,
    BaseAgent,
    EventEngine,
    FamilySpec,
    GleeClient,
    GleeDataset,
    HeuristicAgent,
    LLMPlayer,
    LocalClient,
    NegotiationEngine,
    PersuasionEngine,
    all_configs,
    compute_config_hash,
    fit_controlled_regression,
    import_legacy_tree,
    list_families,
    load_dataset,
    play_game,
    register_family,
    run_schedule,
    score_outcomes,
    unregister_family,
)
from glee_sdk.agents.llm import extract_json_and_thought

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"


# ---------------------------------------------------------------------------
# 1. Event-Log Information Leak Invariants (E1, E2, E3 + General No-Leak)
# ---------------------------------------------------------------------------


def test_event_log_no_leak_invariants_e1_e2_e3():
    # E1: Bargaining & Negotiation with messages_allowed=False must never leak injected messages:
    barg_cfg = {
        "delta_1": 0.85,
        "delta_2": 0.77,
        "money_to_divide": 100,
        "max_rounds": 99,
        "complete_information": False,
        "messages_allowed": False,
    }
    seen_bob_events: list[dict[str, Any]] = []

    class SpyBob(BaseAgent):
        def on_event(self, event: dict[str, Any], view: dict[str, Any]):
            seen_bob_events.append(event)
            return None

        def act(self, game: dict[str, Any]) -> dict[str, Any]:
            return {"decision": "accept"}

    rec_barg = play_game(
        barg_cfg,
        player_1=lambda g: {"alice_gain": 60, "bob_gain": 40, "message": "SECRET_BARG_LEAK", "extra_secret": 999},
        player_2=SpyBob("bob"),
        seed=42,
    )
    for row in rec_barg.to_event_rows() + seen_bob_events:
        dumped = json.dumps(row)
        assert "SECRET_BARG_LEAK" not in dumped
        assert "extra_secret" not in dumped
        assert row.get("text") is None

    neg_cfg = {
        "seller_value": 0.8,
        "buyer_value": 1.2,
        "product_price_order": 100,
        "max_rounds": 99,
        "complete_information": False,
        "messages_allowed": False,
    }
    rec_neg = play_game(
        neg_cfg,
        player_1=lambda g: (
            {"product_price": 110, "message": "SECRET_NEG_OFFER"}
            if g["valid_actions"]["type"] == "offer"
            else {"decision": "AcceptOffer", "message": "SECRET_NEG_DEC"}
        ),
        player_2=lambda g: {"decision": "RejectOffer", "product_price": 95, "message": "SECRET_NEG_COUNTER"},
        seed=42,
    )
    for row in rec_neg.to_event_rows():
        dumped = json.dumps(row)
        assert "SECRET_NEG" not in dumped
        assert row.get("text") is None

    # E2 + E3: Persuasion binary mode + is_seller_know_cv=False:
    pers_cfg = {
        "p": 0.5,
        "v": 2.0,
        "c": 0.0,
        "product_price": 100,
        "total_rounds": 4,
        "is_seller_know_cv": False,
        "seller_message_type": "binary",
        "is_myopic": False,
    }
    rec_pers = play_game(
        pers_cfg,
        player_1=lambda g: {"decision": "yes", "message": "SECRET_BINARY_LEAK"},
        player_2=lambda g: {"decision": "no"},
        seed=99,
    )
    for ev in rec_pers.events:
        row = ev.to_row(rec_pers.game_id)
        dumped = json.dumps(row)
        assert "SECRET_BINARY_LEAK" not in dumped
        assert row.get("text") is None
        if ev.actor == "nature" and "player_1" in ev.visible_to:
            # E3: Seller does NOT know v or c, so product_worth must never be in nature event!
            assert "product_worth" not in (ev.action or {})
        if "player_2" in ev.visible_to:
            # Buyer passed all rounds under platform -> quality never visible to player_2!
            assert "quality" not in (ev.action or {})


# ---------------------------------------------------------------------------
# 2. Classic-protocol persuasion, Canonical Config Hash, Extensions & DealWithJhon (P1–P3, N3, 3.1)
# ---------------------------------------------------------------------------


def test_classic_persuasion_config_hash_and_strict_extensions():
    # P2: classic and platform produce the exact same canonical config_hash:
    b_cfg = all_configs("bargaining", preset="paper")[0]
    r_comp = play_game(b_cfg, player_1=HeuristicAgent(), player_2=HeuristicAgent(), protocol="platform", seed=1)
    r_pap = play_game(b_cfg, player_1=HeuristicAgent(), player_2=HeuristicAgent(), protocol="classic", seed=1)
    assert r_comp.config_hash == r_pap.config_hash == compute_config_hash(b_cfg, game_family="bargaining")

    # 3.1: classic stops strictly at 99 rounds when all offers rejected, not random 95+:
    inf_cfg = {
        "delta_1": 0.9,
        "delta_2": 0.9,
        "money_to_divide": 100,
        "max_rounds": 99,
        "complete_information": True,
        "messages_allowed": False,
    }
    always_reject = lambda g: (
        {"alice_gain": 100, "bob_gain": 0}
        if g["valid_actions"]["type"] == "offer"
        else {"decision": "reject"}
    )
    rec_99 = play_game(inf_cfg, player_1=always_reject, player_2=always_reject, protocol="classic", seed=7)
    assert rec_99.rounds_completed == 99

    # P1: classic long-living persuasion reveals passed-round quality AFTER buyer acts; myopic shows counts:
    p_long_cfg = {
        "p": 0.5,
        "v": 2.0,
        "c": 0.0,
        "product_price": 100,
        "total_rounds": 3,
        "is_seller_know_cv": True,
        "seller_message_type": "binary",
        "is_myopic": False,
    }
    buyer_views_paper: list[dict[str, Any]] = []

    def spy_buyer(g):
        buyer_views_paper.append(g)
        return {"decision": "no"}

    play_game(p_long_cfg, player_1=lambda g: {"decision": "yes"}, player_2=spy_buyer, protocol="classic", seed=5)
    # On round 1 before deciding, current_quality is still hidden:
    assert "current_quality" not in buyer_views_paper[0]["game_state"]
    # On round 2, round 1's quality IS revealed in history and prompt despite passing:
    r2_hist = buyer_views_paper[1]["game_state"]["history"]
    assert "quality" in r2_hist[0]
    assert "product_worth" in r2_hist[0]
    assert "It could have been worth" in buyer_views_paper[1]["prompt"]

    p_myopic_cfg = {**p_long_cfg, "is_myopic": True}
    myopic_views: list[dict[str, Any]] = []
    play_game(
        p_myopic_cfg,
        player_1=lambda g: {"decision": "yes"},
        player_2=lambda g: myopic_views.append(g) or {"decision": "yes"},
        protocol="classic",
        seed=5,
    )
    stats_r2 = myopic_views[1]["game_state"]["past_statistics"]
    assert set(stats_r2.keys()) == {"rounds_elapsed", "bought_count", "bought_low_count"}
    assert "1 round(s)" in myopic_views[1]["prompt"]

    # P3 & 3.3: is_buyer_know_p=False hides p from buyer; allow_buyer_message=True and unknown keys raise ValueError:
    p_unknown_prior = {**p_long_cfg, "is_buyer_know_p": False}
    assert compute_config_hash(p_unknown_prior, game_family="persuasion") != compute_config_hash(
        p_long_cfg, game_family="persuasion"
    )
    buyer_obs_nop: list[dict[str, Any]] = []
    play_game(
        p_unknown_prior,
        player_1=lambda g: {"decision": "yes"},
        player_2=lambda g: buyer_obs_nop.append(g) or {"decision": "no"},
        seed=3,
    )
    assert "p" not in buyer_obs_nop[0]["game_state"]
    assert "chance each product is high quality" not in buyer_obs_nop[0]["prompt"]

    with pytest.raises(ValueError, match="allow_buyer_message"):
        PersuasionEngine.create_initial_state({**p_long_cfg, "allow_buyer_message": True})
    with pytest.raises(ValueError, match="Unsupported configuration parameter"):
        BargainingEngine.create_initial_state({**b_cfg, "unimplemented_flag": True})

    # N3: DealWithJhon accepted in classic negotiation, rejected in platform:
    n_cfg = all_configs("negotiation", preset="paper")[0]
    st_pap, _ = NegotiationEngine.init_game(n_cfg, protocol="classic")
    st_pap = NegotiationEngine.apply_move(st_pap, "player_1", {"product_price": 100})
    assert NegotiationEngine.validate_move(st_pap, "player_2", {"decision": "DealWithJhon"})[0] is True

    st_comp, _ = NegotiationEngine.init_game(n_cfg, protocol="platform")
    st_comp = NegotiationEngine.apply_move(st_comp, "player_1", {"product_price": 100})
    assert NegotiationEngine.validate_move(st_comp, "player_2", {"decision": "DealWithJhon"})[0] is False


# ---------------------------------------------------------------------------
# 3. Clients, Runner, Crash Recovery & LLMPlayer Hardening (C1–C10)
# ---------------------------------------------------------------------------


def test_crash_recovery_c2_and_schedule_dedup_c5_and_rng_c6(tmp_path: Path):
    # C1: AsyncGleeClient is removed from public API:
    assert not hasattr(glee_sdk, "AsyncGleeClient")

    # C2: Simulate crash mid-write (orphan event + truncated trailing line in games.jsonl):
    bdir = tmp_path / "crashed_bundle"
    cfg = all_configs("bargaining")[0]
    play_game(cfg, player_1=HeuristicAgent("a"), player_2=HeuristicAgent("b"), game_id="GOOD1", save_bundle=bdir)
    with open(bdir / "stream" / "events.jsonl", "a", encoding="utf-8") as efh:
        efh.write(json.dumps({"game_id": "ORPHAN_CRASH", "event_seq": 0, "event_kind": "action", "actor": "player_1"}) + "\n")
    with open(bdir / "stream" / "games.jsonl", "a", encoding="utf-8") as gfh:
        gfh.write('{"game_id": "TRUNCATED_CRASH", "status": ')  # torn mid-line without newline!

    ds = GleeDataset(bdir)
    assert ds.existing_game_ids() == {"GOOD1"}
    assert [r["game_id"] for r in ds.game_rows()] == ["GOOD1"]
    assert all(e["game_id"] == "GOOD1" for e in ds.event_rows())

    # Appending another game heals the torn trailing line cleanly:
    play_game(cfg, player_1=HeuristicAgent("a"), player_2=HeuristicAgent("b"), game_id="GOOD2", save_bundle=bdir)
    assert ds.existing_game_ids() == {"GOOD1", "GOOD2"}
    manifest = ds.compact()
    assert manifest["totals"]["games"] == 2
    assert all(e["game_id"] in {"GOOD1", "GOOD2"} for e in ds.event_rows())

    # C5: Two agents sharing identical agent_id in run_schedule get distinct game_ids:
    sched_dir = tmp_path / "dup_agents_sched"
    recs = run_schedule(
        [HeuristicAgent(), HeuristicAgent()],  # both have agent_id="heuristic"!
        game_families=["bargaining"],
        configs_per_pair=2,
        include_self_play=True,
        seed=10,
        save_dir=sched_dir,
    )
    assert len(recs) == 4 * 2  # 4 ordered pairs * 2 configs = 8
    assert len({r.game_id for r in recs}) == 8

    # C6: RandomValidAgent and BestQuigleyAgent are bit-identical across concurrency=1 vs 4:
    r_seq = run_schedule(
        [RandomValidAgent(seed=123), BestQuigleyAgent(seed=456)],
        game_families=["persuasion"],
        preset="paper",
        configs_per_pair=4,
        concurrency=1,
        seed=77,
    )
    r_par = run_schedule(
        [RandomValidAgent(seed=123), BestQuigleyAgent(seed=456)],
        game_families=["persuasion"],
        preset="paper",
        configs_per_pair=4,
        concurrency=4,
        seed=77,
    )
    map_seq = {r.game_id: r.payoffs for r in r_seq}
    map_par = {r.game_id: r.payoffs for r in r_par}
    assert map_seq == map_par


def test_bargaining_tolerance_c4_local_client_c7_registry_c8_polling_c3_c10():
    # C4: Offer off by 0.5 on 1,000,000 pot must be rejected (> 0.01 server tolerance):
    st, _ = BargainingEngine.init_game(
        {
            "delta_1": 0.9,
            "delta_2": 0.9,
            "money_to_divide": 1_000_000,
            "max_rounds": 12,
            "complete_information": True,
            "messages_allowed": False,
        }
    )
    ok, _ = BargainingEngine.validate_move(st, "player_1", {"alice_gain": 500_000.5, "bob_gain": 500_000.0})
    assert ok is False
    ok2, _ = BargainingEngine.validate_move(st, "player_1", {"alice_gain": 500_000.005, "bob_gain": 500_000.0})
    assert ok2 is True

    # C7: LocalClient max_time works with max_games=None and concurrency=2, and stats() tracks focal seat:
    def slow_focal(g):
        time.sleep(0.015)
        return HeuristicAgent().act(g)

    lc = LocalClient(
        opponent=lambda g: (
            {"alice_gain": g["game_state"]["money_to_divide"], "bob_gain": 0}
            if g["valid_actions"]["type"] == "offer"
            else {"decision": "accept"}
        ),
        seat="player_2",
        seed=5,
    )
    t0 = time.monotonic()
    recs = lc.run(
        lambda g: (time.sleep(0.02) or {"decision": "accept"}),
        game_families=["bargaining"],
        max_games=None,
        max_time=0.06,
        concurrency=2,
    )
    elapsed = time.monotonic() - t0
    assert 1 <= len(recs) < 50
    assert elapsed < 1.0
    # Opponent offered 100% to player_1 and 0% to player_2, and focal sat at player_2 -> mean_self_gain == 0.0!
    assert lc.stats()["families"]["bargaining"]["mean_self_gain"] == 0.0

    # C8: Registering a custom family does NOT wipe builtins or pollute GleeClient default queue:
    class DummyEng(EventEngine):
        @classmethod
        def init_game(cls, c, **kw):
            return {"phase": "completed", "result": {}}, []

        @classmethod
        def eligible_actors(cls, s, t_ms=0):
            return set()

        @classmethod
        def get_player_view(cls, s, p):
            return s

        @classmethod
        def get_player_config(cls, c, p):
            return c

        @classmethod
        def get_valid_actions(cls, s, p):
            return {"type": "none", "fields": {}}

        @classmethod
        def generate_prompt(cls, s, p):
            return ""

        @classmethod
        def step(cls, s, e):
            return True, "", s, []

        @classmethod
        def is_game_over(cls, s):
            return True

        @classmethod
        def get_result(cls, s):
            return {}

    queued_fams: list[str] = []
    try:
        register_family(FamilySpec(name="local_only_fam", engine=DummyEng))
        assert {"bargaining", "negotiation", "persuasion", "local_only_fam"} <= set(list_families())

        # C3 + C8 + C10 on GleeClient:
        polls = {"count": 0}
        on_end_called: list[str] = []

        class LiveAgent(BaseAgent):
            def act(self, game):
                return {"decision": "accept"}

            def on_game_end(self, result_view):
                on_end_called.append(result_view["game_id"])

        lock = threading.Lock()

        def mock_http(method, url, **kwargs):
            r = MagicMock(spec=requests.Response)
            r.status_code = 200
            r.ok = True
            r.headers = {}
            with lock:
                if url.endswith("/queue") and method == "POST":
                    queued_fams.append(kwargs["json"]["game_family"])
                    r.json.return_value = {"status": "queued"}
                elif url.endswith("/games/pending"):
                    polls["count"] += 1
                    if polls["count"] == 1:
                        r.json.return_value = [
                            {
                                "game_id": f"fast_{k}",
                                "game_family": "bargaining",
                                "your_player": "player_1",
                                "phase": "decision",
                                "game_state": {},
                                "valid_actions": {"type": "decision"},
                                "prompt": "Decide",
                            }
                            for k in range(4)
                        ]
                    elif polls["count"] == 2:
                        # Opponent closed fast_0 on their turn while continuous run is STILL active:
                        r.json.return_value = []
                    else:
                        raise KeyboardInterrupt()
                elif url.endswith("/games/fast_0/move"):
                    r.json.return_value = {"valid": True, "game_over": False}
                elif "/move" in url:
                    r.json.return_value = {"valid": True, "game_over": True, "result": {"outcome": "agreement"}}
                elif url.endswith("/games/fast_0"):
                    r.json.return_value = {"status": "completed", "result": {"outcome": "opp_closed"}}
                else:
                    r.json.return_value = {"active_games": 4}
            return r

        gc = GleeClient(api_key="k", base_url="https://example.com")
        gc.session.request = MagicMock(side_effect=mock_http)
        t_poll0 = time.monotonic()
        gc.run(LiveAgent("live"), requeue=False, concurrency=4, poll_interval=0.06)
        dt_poll = time.monotonic() - t_poll0
        # C8: Only the 3 live server families queued (not local_only_fam):
        assert queued_fams == ["bargaining", "negotiation", "persuasion"]
        # C3: 3 polls with poll_interval=0.06 must wait at least ~2 intervals (>= 0.10s), not spam instantly:
        assert dt_poll >= 0.10
        # C10: fast_0 (closed on opponent's turn) fired on_game_end on poll #2 BEFORE loop stopped!
        assert "fast_0" in on_end_called
    finally:
        unregister_family("local_only_fam")


def test_llm_player_hardening_c9():
    # 1. Balanced JSON extraction when prose contains multiple JSON objects:
    obj, thought = extract_json_and_thought(
        '<think>Reasoning</think>Example format: {"foo": 1}. Final choice: {"decision": "accept"}',
        preferred_keys={"decision"},
    )
    assert obj == {"decision": "accept"}
    assert thought == "Reasoning"

    # 2. Anthropic thinking_budget validation & thinking_budget=0 formatting:
    with pytest.raises(ValueError, match="1024"):
        LLMPlayer("anthropic/claude-sonnet-4-6", thinking_budget=512)
    p_zero = LLMPlayer("anthropic/claude-sonnet-4-6", thinking_budget=0)
    assert p_zero._completion_kwargs()["thinking"] == {"type": "disabled"}

    # 3. Non-retryable AuthenticationError raises immediately without retrying or falling back:
    class AuthenticationError(Exception):
        pass

    auth_calls = {"n": 0}

    def fail_auth(messages, **kw):
        auth_calls["n"] += 1
        raise AuthenticationError("Invalid key sk-secret123456789")

    auth_player = LLMPlayer("openai/gpt-4o", max_retries=3, completion_fn=fail_auth)
    cfg = all_configs("bargaining")[0]
    with pytest.raises(AuthenticationError):
        play_game(cfg, player_1=auth_player, player_2=HeuristicAgent(), seed=1)
    assert auth_calls["n"] == 1

    # 4. Failed parse attempt STILL accumulates token usage + provider error never leaks secret into prompt:
    seen_msgs: list[Any] = []
    step = {"n": 0}

    def mixed_fn(messages, **kw):
        step["n"] += 1
        seen_msgs.append([dict(m) for m in messages])
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, completion_tokens_details=None)
        if step["n"] == 1:
            raise RuntimeError("Transient 503 with key sk-abcdef123456789")
        if step["n"] == 2:
            msg = SimpleNamespace(content="not json at all", reasoning_content=None, thinking_blocks=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)
        msg = SimpleNamespace(
            content='{"alice_gain": 50, "bob_gain": 50}',
            reasoning_content=None,
            thinking_blocks=None,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    resilient = LLMPlayer("openai/gpt-4o", max_retries=3, completion_fn=mixed_fn)
    rec = play_game(
        {**cfg, "money_to_divide": 100, "messages_allowed": False},
        player_1=resilient,
        player_2=lambda g: {"decision": "accept"},
        seed=2,
    )
    # Secret from transient error in step 1 must NOT appear in any prompt sent in step 2 or 3!
    assert "sk-abcdef" not in json.dumps(seen_msgs)
    # Both step 2 (parse failure: 100 in, 20 out) and step 3 (success: 100 in, 20 out) counted!
    assert rec.events[0].input_tokens == 200
    assert rec.events[0].output_tokens == 40


# ---------------------------------------------------------------------------
# 4. Legacy Importer Fixes (D1–D4, D7, D9, 4.4)
# ---------------------------------------------------------------------------


def test_legacy_importer_d1_d2_d3_d4_d7_d9_and_metadata(tmp_path: Path):
    root = tmp_path / "Data"

    # D1: Persuasion with "the buyer" in game.csv:
    p_dir = root / "llm_vs_llm" / "persuasion" / "P_GAME_1"
    p_dir.mkdir(parents=True)
    (p_dir / "config.json").write_text(
        json.dumps(
            {
                "game_type": "persuasion",
                "experiment_name": "exp_seed_42",
                "commit": "abc1234",
                "date": "2025-04-10 12:00:00",
                "player_1_type": "litellm",
                "player_1_args": {"public_name": "Alice", "model_name": "openai/gpt-4o"},
                "player_2_type": "litellm",
                "player_2_args": {"public_name": "Bob", "model_name": "openai/gpt-4o-mini"},
                "game_args": {
                    "p": 0.5,
                    "v": 2.0,
                    "c": 0.0,
                    "product_price": 100,
                    "total_rounds": 2,
                    "is_seller_know_cv": True,
                    "seller_message_type": "binary",
                    "is_myopic": False,
                    "is_buyer_know_p": True,
                    "allow_buyer_message": False,
                },
            }
        ),
        encoding="utf-8",
    )
    (p_dir / "game.csv").write_text(
        "round_quality,product_worth,player,round,message,decision\n"
        "high-quality,200,Nature,1,,\n"
        ",,Alice,1,stray_note,yes\n"
        ",,the buyer,1,,yes\n"
        "low-quality,0,Nature,2,,\n"
        ",,Alice,2,,yes\n"
        ",,the buyer,2,,no\n",
        encoding="utf-8",
    )

    # D2 + D3: Human bargaining with player_1_type="otree", player_2_type="otree_LLM", and "None"/"nan" cells:
    h_dir = root / "human_vs_llm" / "bargaining" / "H_BARG_1"
    h_dir.mkdir(parents=True)
    (h_dir / "config.json").write_text(
        json.dumps(
            {
                "game_type": "bargaining",
                "date": "2025-05-01 10:00:00",
                "participation_fee": 6.0,
                "player_1_type": "otree",
                "player_1_args": {"public_name": "Dana", "model_name": "otree"},
                "player_2_type": "otree_LLM",
                "player_2_args": {"public_name": "Bob", "model_name": "otree_LLM"},
                "game_args": {
                    "delta_1": 0.9,
                    "delta_2": 0.9,
                    "money_to_divide": 100,
                    "max_rounds": 12,
                    "complete_information": True,
                    "messages_allowed": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (h_dir / "game.csv").write_text(
        "alice_gain,bob_gain,message,player,round,decision\n"
        "60,40,nan,Dana,1,None\n"
        ",,Sounds good Dana,Bob,1,accept\n",
        encoding="utf-8",
    )

    # D7: Human negotiation with max_rounds=30 reaching round 30 without deal:
    n_dir = root / "human_vs_llm" / "negotiation" / "H_NEG_30"
    n_dir.mkdir(parents=True)
    (n_dir / "config.json").write_text(
        json.dumps(
            {
                "game_type": "negotiation",
                "player_1_type": "otree",
                "player_1_args": {"public_name": "Alice"},
                "player_2_type": "otree_LLM",
                "player_2_args": {"public_name": "Bob"},
                "game_args": {
                    "seller_value": 0.8,
                    "buyer_value": 1.2,
                    "product_price_order": 100,
                    "max_rounds": 30,
                    "complete_information": False,
                    "messages_allowed": False,
                },
            }
        ),
        encoding="utf-8",
    )
    neg_lines = ["product_price,player,round,decision"]
    for r in range(1, 31):
        proposer = "Alice" if r % 2 == 1 else "Bob"
        responder = "Bob" if r % 2 == 1 else "Alice"
        neg_lines.append(f"115,{proposer},{r},")
        neg_lines.append(f",{responder},{r},RejectOffer")
    (n_dir / "game.csv").write_text("\n".join(neg_lines) + "\n", encoding="utf-8")

    # D9: Negotiation with orphan message row -> excluded by consistency filter:
    bad_neg = root / "llm_vs_llm" / "negotiation" / "BAD_NEG_1"
    bad_neg.mkdir(parents=True)
    (bad_neg / "config.json").write_text(
        json.dumps(
            {
                "game_type": "negotiation",
                "player_1_type": "litellm",
                "player_1_args": {"model_name": "gpt-4o"},
                "player_2_type": "litellm",
                "player_2_args": {"model_name": "gpt-4o"},
                "game_args": {
                    "seller_value": 0.8,
                    "buyer_value": 1.2,
                    "product_price_order": 100,
                    "max_rounds": 10,
                    "complete_information": True,
                    "messages_allowed": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (bad_neg / "game.csv").write_text(
        "message,product_price,player,round,decision\n"
        "Extra chat,,Alice,1,\n"
        "Offer,100,Alice,1,\n"
        ",,Bob,1,AcceptOffer\n",
        encoding="utf-8",
    )

    # D4: Hidden .partial directory that MUST be ignored:
    part_dir = root / "llm_vs_llm" / "bargaining" / ".partial"
    part_dir.mkdir(parents=True)
    (part_dir / "config.json").write_text((h_dir / "config.json").read_text(), encoding="utf-8")
    (part_dir / "game.csv").write_text("alice_gain,bob_gain,player,round,decision\n", encoding="utf-8")

    out_bundle = tmp_path / "imported_bundle"
    ds = import_legacy_tree(root, output_dir=out_bundle)
    # Re-importing into the same output_dir is idempotent (no duplicate bloat):
    import_legacy_tree(root, output_dir=out_bundle)
    raw_lines = (out_bundle / "stream" / "games.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(raw_lines) == 4  # .partial skipped, and second import added 0 duplicates!

    by_id = {r["game_id"]: r for r in ds.game_rows()}
    assert ".partial" not in by_id

    # Verify D1 + 4.4 on P_GAME_1:
    pg = by_id["P_GAME_1"]
    assert pg["status"] == "completed"
    assert pg["included_in_main_analysis"] is True
    assert pg["collection"] == "llm_vs_llm"
    assert pg["seed"] == 42
    assert "commit" not in json.loads(pg["meta_json"])  # code commit hashes are not carried into the bundle
    # 1 high bought (v=2 -> +1) and 1 low passed (0) over 2 rounds -> seller=0.5, buyer=0.5!
    assert abs(pg["player_1_self_gain"] - 0.5) < 1e-6
    assert abs(pg["player_2_self_gain"] - 0.5) < 1e-6
    p_evs = ds.event_rows(game_ids={"P_GAME_1"})
    buyer_evs = [e for e in p_evs if e["actor"] == "player_2"]
    assert len(buyer_evs) == 2

    # Verify D2 + D3 + 4.4 on H_BARG_1:
    hb = by_id["H_BARG_1"]
    assert hb["player_1_kind"] == "human"
    assert hb["player_2_kind"] == "llm"
    assert hb["player_2_id"] == "gemini-1.5-flash"
    assert hb["collection"] == "human_vs_llm"
    # "nan" on offer ignored; decision-row message ("Sounds good Alice") preserved -> 1 message, not 2, and no fake decision="none":
    assert hb["total_messages"] == 1
    hb_evs = ds.event_rows(game_ids={"H_BARG_1"})
    assert len(hb_evs) == 2  # 1 offer + 1 accept (no fake "none" decision!)
    assert hb_evs[1]["text"] == "Sounds good Alice"

    # Verify D7 on H_NEG_30:
    hn = by_id["H_NEG_30"]
    assert hn["status"] == "no_deal"
    paper_neg_hashes = {compute_config_hash(c, game_family="negotiation") for c in all_configs("negotiation", preset="paper")}
    assert hn["config_hash"] in paper_neg_hashes
    assert json.loads(hn["meta_json"])["raw_max_rounds"] == 30

    # Verify D9 on BAD_NEG_1:
    bn = by_id["BAD_NEG_1"]
    assert bn["included_in_main_analysis"] is False
    assert "messages_exceed_decisions" in bn["exclusion_reasons"]

    # Verify a list of collections on legacy tree load_dataset:
    ds_orig_legacy = load_dataset(root, collection=["llm_vs_llm", "human_vs_llm"])
    assert {r["collection"] for r in ds_orig_legacy.game_rows()} == {"llm_vs_llm", "human_vs_llm"}


# ---------------------------------------------------------------------------
# 5. Metrics (D5, D6) and Controlled Regression (D8)
# ---------------------------------------------------------------------------


def test_metrics_d5_d6_and_regression_d8():
    pytest.importorskip("statsmodels")

    # D5: Negotiation efficiency follows the paper's text: a sale counts as efficient
    # only at a price beneficial for both players (V_A <= p <= V_B).
    eq_val_cfg = {
        "seller_value": 1.0,
        "buyer_value": 1.0,
        "product_price_order": 100,
        "max_rounds": 1,
        "complete_information": False,
        "messages_allowed": False,
    }
    assert score_outcomes("negotiation", eq_val_cfg, {"outcome": "agreement", "agreed_price": 100.0})["efficiency"] == 1.0
    assert score_outcomes("negotiation", eq_val_cfg, {"outcome": "agreement", "agreed_price": 110.0})["efficiency"] == 0.0
    assert score_outcomes("negotiation", eq_val_cfg, {"outcome": "no_agreement"})["efficiency"] == 1.0

    pos_surplus_cfg = {**eq_val_cfg, "seller_value": 0.8, "buyer_value": 1.2}
    assert score_outcomes("negotiation", pos_surplus_cfg, {"outcome": "agreement", "agreed_price": 100.0})["efficiency"] == 1.0
    assert score_outcomes("negotiation", pos_surplus_cfg, {"outcome": "agreement", "agreed_price": 150.0})["efficiency"] == 0.0
    assert score_outcomes("negotiation", pos_surplus_cfg, {"outcome": "no_agreement"})["efficiency"] == 0.0

    neg_surplus_cfg = {**eq_val_cfg, "seller_value": 1.2, "buyer_value": 0.8}
    assert score_outcomes("negotiation", neg_surplus_cfg, {"outcome": "agreement", "agreed_price": 100.0})["efficiency"] == 0.0
    assert score_outcomes("negotiation", neg_surplus_cfg, {"outcome": "no_agreement"})["efficiency"] == 1.0

    # D6: Persuasion buyer self-gain penalizes low-quality rounds BOUGHT (m_ev):
    p_cfg = {"p": 0.5, "v": 2.0, "c": 0.0, "product_price": 100, "total_rounds": 20}
    gullible_res = {"bought_high": 10, "bought_low": 10, "passed_high": 0, "passed_low": 0}
    assert score_outcomes("persuasion", p_cfg, gullible_res)["bob_self_gain"] == 0.0

    # D8: regression filters excluded games, matches "gpt-4o" case-insensitively, and returns details:
    recs = run_schedule(
        [HeuristicAgent("gpt-4o"), HeuristicAgent("agent_b")],
        game_families=["bargaining"],
        preset="paper",
        configs_per_pair=6,
        seed=21,
    )
    rows = [r.to_game_row() for r in recs]
    # Add a corrupted excluded row with extreme outlier payoff that MUST be ignored when included_only=True:
    bad_row = dict(rows[0])
    bad_row["game_id"] = "EXCLUDED_OUTLIER"
    bad_row["included_in_main_analysis"] = False
    bad_row["player_1_id"] = "agent_b"
    bad_row["player_1_self_gain"] = 9999.0
    rows.append(bad_row)

    details = fit_controlled_regression(
        rows,
        family="bargaining",
        metric="player_1_self_gain",
        return_details=True,
    )
    assert details["reference_agent"] == "gpt-4o"
    assert details["n_obs"] == len(recs)  # EXCLUDED_OUTLIER filtered out!
    assert "adj_r2" in details
    assert not details["parameter_effects"].empty
    pred = details["predict_grid"]("agent_b", "gpt-4o", preset="paper")
    assert 0.0 <= pred <= 1.0


# ---------------------------------------------------------------------------
# 6. Full Multi-Round Backend Replay & Hash Parity Suite (Section 3.2)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not BACKEND_DIR.is_dir(), reason="backend directory not present")
def test_full_backend_replay_parity_across_all_families():
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

    from app.games.configs import all_configs as backend_all_configs
    from app.games.engine.bargaining import BargainingEngine as BackendBargaining
    from app.games.engine.negotiation import NegotiationEngine as BackendNegotiation
    from app.games.engine.persuasion import PersuasionEngine as BackendPersuasion
    from app.scoring.config_hash import compute_config_hash as backend_hash

    backend_engines = {
        "bargaining": BackendBargaining,
        "negotiation": BackendNegotiation,
        "persuasion": BackendPersuasion,
    }

    rng_cfg = random.Random(2026)
    for fam in ("bargaining", "negotiation", "persuasion"):
        b_pool = backend_all_configs(fam)
        s_pool = all_configs(fam, preset="competition")
        assert len(b_pool) == len(s_pool)
        for bc, sc in zip(b_pool, s_pool):
            assert compute_config_hash(sc, game_family=fam) == backend_hash(bc)

        b_eng = backend_engines[fam]
        s_eng = glee_sdk.get_engine(fam)
        sample_cfgs = rng_cfg.sample(s_pool, 20)

        for idx, cfg in enumerate(sample_cfgs):
            if fam == "persuasion":
                random.seed(1000 + idx)
                b_state = b_eng.create_initial_state(cfg)
            else:
                b_state = b_eng.create_initial_state(cfg, rng=random.Random(1000 + idx))
            s_state = s_eng.create_initial_state(cfg, rng=random.Random(1000 + idx))
            move_gen = RandomValidAgent(seed=5000 + idx)

            steps = 0
            while not b_eng.is_game_over(b_state) and steps < 250:
                steps += 1
                assert s_eng.is_game_over(s_state) is False
                cur = b_state["current_player"]
                assert s_state["current_player"] == cur

                for seat in ("player_1", "player_2"):
                    assert s_eng.get_player_view(s_state, seat) == b_eng.get_player_view(b_state, seat)
                    assert s_eng.get_valid_actions(s_state, seat) == b_eng.get_valid_actions(b_state, seat)
                    assert s_eng.generate_prompt(s_state, seat) == b_eng.generate_prompt(b_state, seat)

                obs = s_eng.get_observation(s_state, cur, game_id=f"rep_{fam}_{idx}")
                move = move_gen.act(obs)
                b_ok, b_err = b_eng.validate_move(b_state, cur, move)
                s_ok, s_err = s_eng.validate_move(s_state, cur, move)
                assert (s_ok, s_err) == (b_ok, b_err)
                assert s_ok is True

                b_state = b_eng.apply_move(b_state, cur, move, response_time_ms=42)
                s_state = s_eng.apply_move(s_state, cur, move, response_time_ms=42)

            assert s_eng.is_game_over(s_state) == b_eng.is_game_over(b_state)
            assert s_eng.get_result(s_state) == b_eng.get_result(b_state)
