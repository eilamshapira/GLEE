"""Tests for event-driven engines, simultaneous barriers, clocks, LocalClient, schedule resume, and WS/HTTP clients."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from glee_sdk import (
    AgentCooldownError,
    BaseAgent,
    ContentPart,
    EmittedEvent,
    EventEngine,
    FamilySpec,
    GleeClient,
    HeuristicAgent,
    InputEvent,
    LocalClient,
    SimultaneousStageEngine,
    VirtualClock,
    all_configs,
    load_dataset,
    play_game,
    register_family,
    run_schedule,
    unregister_family,
)


def test_simultaneous_stage_engine_buffers_without_leaking_staged_moves():
    class SealedPriceEngine(SimultaneousStageEngine):
        @classmethod
        def init_game(cls, config, *, rng=None, protocol="platform", framing="canonical"):
            return {"game_family": "sealed_price", "round": 1, "phase": "submit", "result": None, "_next_seq": 0}, []

        @classmethod
        def required_actors(cls, state):
            return ("player_1", "player_2")

        @classmethod
        def get_player_view(cls, state, player):
            from glee_sdk.engine.base import strip_internal_keys

            return strip_internal_keys(dict(state))

        @classmethod
        def get_player_config(cls, config, player):
            return dict(config)

        @classmethod
        def get_valid_actions(cls, state, player):
            return {"type": "bid", "fields": {"price": "number"}}

        @classmethod
        def generate_prompt(cls, state, player):
            return f"Submit sealed price as {player}."

        @classmethod
        def validate_stage_move(cls, state, player, move):
            if "price" not in move or float(move["price"]) < 0:
                return False, "Missing or negative price"
            return True, ""

        @classmethod
        def resolve_stage(cls, state, staged_moves, t_ms):
            p1 = float(staged_moves["player_1"]["price"])
            p2 = float(staged_moves["player_2"]["price"])
            trade = p1 <= p2
            mid = (p1 + p2) / 2.0 if trade else 0.0
            next_st = dict(state)
            next_st["phase"] = "completed"
            next_st["result"] = {
                "outcome": "agreement" if trade else "no_deal",
                "payoffs": {"player_1": mid if trade else 0.0, "player_2": (100.0 - mid) if trade else 0.0},
            }
            ev = EmittedEvent(
                event_seq=0, t_game_ms=t_ms, stage="main", round=1, phase="completed",
                event_kind="action", actor="engine", channel="public",
                visible_to=("player_1", "player_2"), action_type="reveal",
                action={"p1": p1, "p2": p2, "trade": trade},
            )
            return next_st, [ev]

        @classmethod
        def is_game_over(cls, state):
            return state["phase"] == "completed"

        @classmethod
        def get_result(cls, state):
            return state["result"]

    seen_by_p2_during_act = {}

    def p2_strategy(game):
        seen_by_p2_during_act.update(game["game_state"])
        return {"price": 70}

    try:
        register_family(FamilySpec(name="sealed_price", engine=SealedPriceEngine, grids={"paper": {" dummy": (1,)}}))
        rec = play_game(
            {"game_family": "sealed_price"},
            player_1=lambda g: {"price": 50},
            player_2=p2_strategy,
            game_family="sealed_price",
        )
        # player_2 must NOT see player_1's staged move while submitting!
        assert "_staged_moves" not in seen_by_p2_during_act
        assert rec.status == "completed"
        assert rec.payoffs == {"player_1": 60.0, "player_2": 40.0}
    finally:
        unregister_family("sealed_price")


def test_clock_wakeup_reactive_on_event_and_binary_attachments(tmp_path: Path):
    class TimedProposalEngine(EventEngine):
        interaction_mode = "event_driven"

        @classmethod
        def init_game(cls, config, *, rng=None, protocol="platform", framing="canonical"):
            return {
                "game_family": "timed_proposal",
                "phase": "open",
                "deadline_ms": 1000,
                "offer": None,
                "result": None,
                "_next_seq": 0,
            }, []

        @classmethod
        def eligible_actors(cls, state, t_ms=0):
            return set() if state["phase"] == "completed" else {"player_1", "player_2"}

        @classmethod
        def next_wakeup_ms(cls, state):
            if state["phase"] == "completed":
                return None
            if state["offer"] is not None:
                return min(state["offer"]["expires_ms"], state["deadline_ms"])
            return state["deadline_ms"]

        @classmethod
        def get_player_view(cls, state, player):
            return {k: v for k, v in state.items() if not k.startswith("_")}

        @classmethod
        def get_player_config(cls, config, player):
            return dict(config)

        @classmethod
        def get_valid_actions(cls, state, player):
            return {"type": "open_action", "fields": {"op": "propose | accept | hold"}}

        @classmethod
        def generate_prompt(cls, state, player):
            return f"Open stage for {player}."

        @classmethod
        def step(cls, state, event: InputEvent):
            st = dict(state)
            seq = st["_next_seq"]
            if event.kind == "clock_tick":
                if st["offer"] and event.t_ms >= st["offer"]["expires_ms"]:
                    st["offer"] = None
                    st["_next_seq"] = seq + 1
                    return True, "", st, [
                        EmittedEvent(
                            event_seq=seq, t_game_ms=event.t_ms, stage="main", round=None,
                            phase="open", event_kind="clock_tick", actor="clock",
                            channel="public", visible_to=("player_1", "player_2"),
                            action_type="offer_expired", action={},
                        )
                    ]
                if event.t_ms >= st["deadline_ms"]:
                    st["phase"] = "completed"
                    st["result"] = {"outcome": "no_deal", "payoffs": {"player_1": 0.0, "player_2": 0.0}}
                    st["_next_seq"] = seq + 1
                    return True, "", st, [
                        EmittedEvent(
                            event_seq=seq, t_game_ms=event.t_ms, stage="main", round=None,
                            phase="completed", event_kind="clock_tick", actor="clock",
                            channel="public", visible_to=("player_1", "player_2"),
                            action_type="deadline", action={},
                        )
                    ]
                return True, "", st, []

            op = event.action.get("op")
            if op == "propose":
                st["offer"] = {"by": event.actor, "val": event.action["val"], "expires_ms": event.t_ms + int(event.action["ttl"])}
                st["_next_seq"] = seq + 1
                return True, "", st, [
                    EmittedEvent(
                        event_seq=seq, t_game_ms=event.t_ms, stage="main", round=None,
                        phase="open", event_kind="action", actor=event.actor,
                        channel="public", visible_to=("player_1", "player_2"),
                        action_type="propose", action=dict(event.action),
                        content=event.content,
                        attachments=tuple(p.ref for p in event.content if p.ref is not None),
                        supersedes_seq=event.supersedes_seq,
                    )
                ]
            if op == "accept" and st["offer"] and st["offer"]["by"] != event.actor:
                v = float(st["offer"]["val"])
                st["phase"] = "completed"
                st["result"] = {"outcome": "agreement", "payoffs": {"player_1": v, "player_2": 100.0 - v}}
                st["_next_seq"] = seq + 1
                return True, "", st, [
                    EmittedEvent(
                        event_seq=seq, t_game_ms=event.t_ms, stage="main", round=None,
                        phase="completed", event_kind="action", actor=event.actor,
                        channel="public", visible_to=("player_1", "player_2"),
                        action_type="accept", action=dict(event.action),
                        supersedes_seq=event.supersedes_seq,
                    )
                ]
            return False, "Invalid op", state, []

        @classmethod
        def is_game_over(cls, state):
            return state["phase"] == "completed"

        @classmethod
        def get_result(cls, state):
            return state["result"]

    class ProposerWithPayload(BaseAgent):
        def __init__(self):
            super().__init__("proposer")
            self.calls = 0

        def act(self, game):
            self.calls += 1
            if self.calls == 1:
                # First offer has tiny TTL=10ms -> nobody accepts -> clock expires it!
                return {"op": "propose", "val": 90, "ttl": 10}
            if self.calls == 2:
                # Second offer carries a binary payload attachment -> triggers reactive accept!
                return {
                    "op": "propose",
                    "val": 60,
                    "ttl": 500,
                    "_parts": [
                        ContentPart(
                            kind="payload",
                            mime_type="application/octet-stream",
                            data=b"\x00\x01\x02\x03binary-spec",
                            metadata={"tag": "spec_v1"},
                        )
                    ],
                }
            return None

    class ReactiveResponder(BaseAgent):
        def __init__(self):
            super().__init__("reactive_bob")
            self.ended = False

        def act(self, game):
            return None  # waits passively unless reacting to an attractive event

        def on_event(self, event, view):
            if event["action_type"] == "propose":
                act = json.loads(event["action_json"])
                if act["val"] <= 60:
                    return {"op": "accept"}
            return None

        def on_game_end(self, result_view):
            self.ended = True

    bob = ReactiveResponder()
    bundle_dir = tmp_path / "timed_bundle"
    try:
        register_family(FamilySpec(name="timed_proposal", engine=TimedProposalEngine))
        rec = play_game(
            {"game_family": "timed_proposal"},
            player_1=ProposerWithPayload(),
            player_2=bob,
            game_family="timed_proposal",
            clock=VirtualClock(start_ms=0, default_step_ms=20),
            save_bundle=bundle_dir,
        )
        assert bob.ended is True
        assert rec.status == "completed"
        assert rec.payoffs == {"player_1": 60.0, "player_2": 40.0}
        # Verify clock_tick expiry fired AND reactive accept recorded supersedes_seq:
        assert any(e.event_kind == "clock_tick" and e.action_type == "offer_expired" for e in rec.events)
        accept_ev = next(e for e in rec.events if e.action_type == "accept")
        assert accept_ev.supersedes_seq is not None

        # Verify binary attachment persisted in content-addressed assets/ store:
        ds = load_dataset(bundle_dir)
        ds.compact()
        ev_rows = ds.event_rows()
        att_rows = [a for r in ev_rows for a in r["attachments"]]
        assert len(att_rows) == 1
        assert ds.open_asset(att_rows[0]) == b"\x00\x01\x02\x03binary-spec"
    finally:
        unregister_family("timed_proposal")


def test_invalid_attempts_recorded_and_self_corrected_via_last_error():
    cfg = all_configs("bargaining", preset="competition")[0]
    seen_errors = []

    def sloppy_then_valid(game):
        if game.get("last_error"):
            seen_errors.append(game["last_error"])
            half = game["game_state"]["money_to_divide"] / 2
            return {"alice_gain": half, "bob_gain": half}
        if game["valid_actions"]["type"] == "offer":
            return {"alice_gain": -10, "bob_gain": 999999}  # invalid on 1st try!
        return {"decision": "accept"}

    rec = play_game(cfg, player_1=sloppy_then_valid, player_2=HeuristicAgent(), seed=1)
    assert rec.status == "completed"
    assert len(seen_errors) == 1
    inv_events = [e for e in rec.events if e.event_kind == "invalid_attempt"]
    assert len(inv_events) == 1


def test_local_client_and_schedule_resumption(tmp_path: Path):
    save_dir = tmp_path / "sched_run"
    lc = LocalClient(opponent=HeuristicAgent(), seed=123, save_dir=tmp_path / "lc_run")
    recs = lc.run(HeuristicAgent("focal"), max_games=6, concurrency=2)
    assert len(recs) == 6
    assert lc.stats()["games_completed"] == 6

    # Schedule run: first run 2 configs/pair, then resume with 4 configs/pair:
    a1, a2 = HeuristicAgent("h1"), HeuristicAgent("h2")
    r_part1 = run_schedule(
        [a1, a2],
        game_families=["bargaining"],
        configs_per_pair=2,
        include_self_play=False,
        seed=55,
        save_dir=save_dir,
        compact_on_finish=False,
    )
    assert len(r_part1) == 4  # 2 ordered pairs * 2 configs

    # Re-running the exact same schedule skips all 4 already-completed games!
    r_resume = run_schedule(
        [a1, a2],
        game_families=["bargaining"],
        configs_per_pair=2,
        include_self_play=False,
        seed=55,
        save_dir=save_dir,
        compact_on_finish=True,
    )
    assert len(r_resume) == 0
    ds = load_dataset(save_dir)
    assert len(ds.game_rows()) == 4


def test_glee_client_cooldown_prevalidate_lifecycle_and_nonblocking():
    # 1. AgentCooldownError typed mapping:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = 403
    resp.ok = False
    resp.headers = {}
    resp.json.return_value = {
        "detail": {
            "code": "agent_cooldown",
            "message": "Paused; try again after 2026-10-01T12:30:00Z.",
        }
    }
    client = GleeClient(api_key="k", base_url="https://example.com")
    client.session.request = MagicMock(return_value=resp)
    with pytest.raises(AgentCooldownError) as exc:
        client.queue("bargaining")
    assert exc.value.cooldown_until == "2026-10-01T12:30:00Z"

    # 2. Local prevalidation catches bad sum without calling POST /move, and feeds last_error:
    pre_client = GleeClient(api_key="k", base_url="https://example.com", prevalidate=True)
    pre_client.move = MagicMock(return_value={"valid": True, "game_over": True, "result": {}})
    full_game = {
        "game_id": "g_pre",
        "game_family": "bargaining",
        "your_player": "player_1",
        "phase": "offer",
        "game_state": {"round": 1, "money_to_divide": 100, "messages_allowed": False},
        "valid_actions": {"type": "offer"},
        "prompt": "Offer.",
    }
    assert pre_client._handle_game(lambda g: {"alice_gain": 10, "bob_gain": 10}, full_game) is False
    assert pre_client.move.call_count == 0  # blocked locally before hitting network!
    # Next call receives last_error and fixes its offer:
    seen_last_err = {}

    def fixer(g):
        seen_last_err.update(g.get("last_error") or {})
        return {"alice_gain": 50, "bob_gain": 50}

    assert pre_client._handle_game(fixer, full_game) is True
    assert "Gains must sum to 100" in seen_last_err["error"]
    assert pre_client.move.call_count == 1

    # 3. Non-blocking concurrency + BaseAgent on_game_start / on_game_end when opponent closes:
    events_seen = {"starts": [], "ends": []}

    class TrackedAgent(BaseAgent):
        def on_game_start(self, init_view):
            events_seen["starts"].append(init_view["game_id"])

        def act(self, game):
            if game["game_id"] == "slow_g":
                time.sleep(0.08)
            return {"decision": "accept"}

        def on_game_end(self, result_view):
            events_seen["ends"].append((result_view["game_id"], result_view["result"]))

    lock = threading.Lock()
    polls = {"n": 0}

    def router(method, url, **kwargs):
        r = MagicMock(spec=requests.Response)
        r.status_code = 200
        r.ok = True
        r.headers = {}
        with lock:
            if url.endswith("/queue"):
                r.json.return_value = {"status": "queued"}
            elif url.endswith("/stats"):
                r.json.return_value = {"active_games": 0}
            elif url.endswith("/games/pending"):
                polls["n"] += 1
                if polls["n"] == 1:
                    r.json.return_value = [
                        {**full_game, "game_id": "slow_g", "phase": "decision"},
                        {**full_game, "game_id": "opp_closed_g", "phase": "decision"},
                    ]
                else:
                    r.json.return_value = []
            elif url.endswith("/games/slow_g/move"):
                r.json.return_value = {"valid": True, "game_over": True, "result": {"outcome": "agreement"}}
            elif url.endswith("/games/opp_closed_g/move"):
                # Our move didn't end the game; opponent closed it afterward!
                r.json.return_value = {"valid": True, "game_over": False}
            elif url.endswith("/games/opp_closed_g"):
                r.json.return_value = {"status": "completed", "result": {"outcome": "opponent_accepted"}}
            else:
                r.json.return_value = {}
        return r

    c2 = GleeClient(api_key="k", base_url="https://example.com")
    c2.session.request = MagicMock(side_effect=router)
    c2.run(
        TrackedAgent("tracker"),
        game_families=["bargaining"],
        requeue=False,
        max_games=1,
        concurrency=2,
        poll_interval=0.01,
    )
    assert set(events_seen["starts"]) == {"slow_g", "opp_closed_g"}
    ended_ids = {gid for gid, _ in events_seen["ends"]}
    assert ended_ids == {"slow_g", "opp_closed_g"}
