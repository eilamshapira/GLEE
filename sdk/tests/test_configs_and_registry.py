"""Tests for configuration grids, presets, canonical hashing, and family registration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from glee_sdk import (
    EventEngine,
    FamilySpec,
    InputEvent,
    all_configs,
    all_families_configs,
    compute_config_hash,
    get_family,
    get_random_config,
    list_families,
    play_game,
    register_family,
    unregister_family,
)
from glee_sdk.types import EmittedEvent

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"


def test_paper_grid_has_exact_1320_configs_and_unique_hashes():
    by_fam = all_families_configs(preset="paper")
    assert len(by_fam["bargaining"]) == 384
    assert len(by_fam["negotiation"]) == 576
    assert len(by_fam["persuasion"]) == 360
    assert sum(len(v) for v in by_fam.values()) == 1320

    for fam, cfgs in by_fam.items():
        hashes = {compute_config_hash(c, game_family=fam) for c in cfgs}
        assert len(hashes) == len(cfgs)


def test_competition_grid_has_exact_960_configs():
    by_fam = all_families_configs(preset="competition")
    assert len(by_fam["bargaining"]) == 384
    assert len(by_fam["negotiation"]) == 396
    assert len(by_fam["persuasion"]) == 180
    assert sum(len(v) for v in by_fam.values()) == 960


def test_extension_defaults_preserve_historical_config_hashes():
    for fam in ("bargaining", "negotiation", "persuasion"):
        cfg = all_configs(fam, preset="paper")[0]
        h_base = compute_config_hash(cfg, game_family=fam)
        cfg_with_defaults = {
            **cfg,
            "framing": "canonical",
            "protocol": "platform",
            "interaction_mode": "turn_based",
            "_internal_seed": 999,
        }
        if fam == "persuasion":
            cfg_with_defaults["is_buyer_know_p"] = True
            cfg_with_defaults["allow_buyer_message"] = False
        assert compute_config_hash(cfg_with_defaults, game_family=fam) == h_base

        # Non-default extension value produces a distinct, collision-free hash:
        cfg_reframed = {**cfg_with_defaults, "framing": "naturalistic_business"}
        assert compute_config_hash(cfg_reframed, game_family=fam) != h_base


@pytest.mark.skipif(not BACKEND_DIR.is_dir(), reason="backend directory not present")
def test_exact_bit_for_bit_hash_parity_with_competition_backend():
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    from app.games.configs import all_configs as backend_all_configs
    from app.scoring.config_hash import compute_config_hash as backend_hash

    for fam in ("bargaining", "negotiation", "persuasion"):
        b_cfgs = backend_all_configs(fam)
        s_cfgs = all_configs(fam, preset="competition")
        assert len(b_cfgs) == len(s_cfgs)
        for bc, sc in zip(b_cfgs, s_cfgs):
            assert bc == sc
            assert compute_config_hash(sc, game_family=fam) == backend_hash(bc)


def test_random_config_and_unknown_errors():
    for fam in ("bargaining", "negotiation", "persuasion"):
        disp, truth = get_random_config(fam, preset="paper")
        assert disp == truth
    with pytest.raises(ValueError):
        all_configs("unknown_family")
    with pytest.raises(ValueError):
        all_configs("bargaining", preset="nonexistent_preset")


def test_custom_three_player_family_registration_end_to_end():
    class ResourceSplitEngine(EventEngine):
        interaction_mode = "turn_based"

        @classmethod
        def players(cls, config: dict[str, Any]) -> tuple[str, ...]:
            return ("player_1", "player_2", "player_3")

        @classmethod
        def roles(cls, config: dict[str, Any]) -> dict[str, str]:
            return {"player_1": "chair", "player_2": "member_a", "player_3": "member_b"}

        @classmethod
        def init_game(cls, config, *, rng=None, protocol="platform", framing="canonical"):
            return {
                "game_family": "tri_split",
                "phase": "propose",
                "pot": config["pot"],
                "votes": {},
                "proposal": None,
                "result": None,
                "_seq": 0,
            }, []

        @classmethod
        def eligible_actors(cls, state, t_ms=0):
            if state["phase"] == "completed":
                return set()
            if state["phase"] == "propose":
                return {"player_1"}
            return {s for s in ("player_2", "player_3") if s not in state["votes"]}

        @classmethod
        def get_player_view(cls, state, player):
            return {k: v for k, v in state.items() if not k.startswith("_")}

        @classmethod
        def get_player_config(cls, config, player):
            return dict(config)

        @classmethod
        def get_valid_actions(cls, state, player):
            if state["phase"] == "propose" and player == "player_1":
                return {"type": "propose", "fields": {"shares": "list of 3 numbers"}}
            if state["phase"] == "vote" and player in ("player_2", "player_3"):
                return {"type": "vote", "fields": {"approve": "bool"}}
            return {"type": "wait", "fields": {}}

        @classmethod
        def generate_prompt(cls, state, player):
            return f"Seat {player} in phase {state['phase']} over pot {state['pot']}."

        @classmethod
        def step(cls, state, event: InputEvent):
            st = dict(state)
            seq = st["_seq"]
            if st["phase"] == "propose" and event.actor == "player_1":
                shares = event.action.get("shares")
                if not isinstance(shares, list) or len(shares) != 3 or sum(shares) != st["pot"]:
                    return False, "Invalid 3-way split", state, []
                st["proposal"] = shares
                st["phase"] = "vote"
                st["_seq"] = seq + 1
                return True, "", st, [
                    EmittedEvent(
                        event_seq=seq, t_game_ms=event.t_ms, stage="main", round=1,
                        phase="propose", event_kind="action", actor="player_1",
                        channel="public", visible_to=("player_1", "player_2", "player_3"),
                        action_type="propose", action=dict(event.action),
                    )
                ]
            if st["phase"] == "vote" and event.actor in ("player_2", "player_3"):
                votes = dict(st["votes"])
                votes[event.actor] = bool(event.action.get("approve"))
                st["votes"] = votes
                st["_seq"] = seq + 1
                ev = EmittedEvent(
                    event_seq=seq, t_game_ms=event.t_ms, stage="main", round=1,
                    phase="vote", event_kind="action", actor=event.actor,
                    channel="public", visible_to=("player_1", "player_2", "player_3"),
                    action_type="vote", action=dict(event.action),
                )
                if len(votes) == 2:
                    st["phase"] = "completed"
                    if all(votes.values()):
                        s = st["proposal"]
                        st["result"] = {
                            "outcome": "agreement",
                            "payoffs": {"player_1": s[0], "player_2": s[1], "player_3": s[2]},
                        }
                    else:
                        st["result"] = {
                            "outcome": "no_deal",
                            "payoffs": {"player_1": 0.0, "player_2": 0.0, "player_3": 0.0},
                        }
                return True, "", st, [ev]
            return False, "Invalid move", state, []

        @classmethod
        def is_game_over(cls, state):
            return state["phase"] == "completed"

        @classmethod
        def get_result(cls, state):
            return state["result"]

    try:
        register_family(
            FamilySpec(
                name="tri_split",
                engine=ResourceSplitEngine,
                grids={"paper": {"pot": (300, 600)}},
                roles={"player_1": "chair", "player_2": "member_a", "player_3": "member_b"},
            )
        )
        assert "tri_split" in list_families()
        assert get_family("tri_split").name == "tri_split"
        cfgs = all_configs("tri_split", preset="paper")
        assert len(cfgs) == 2

        rec = play_game(
            {"pot": 300, "num_players": 3},
            players={
                "player_1": lambda g: {"shares": [100, 100, 100]},
                "player_2": lambda g: {"approve": True},
                "player_3": lambda g: {"approve": True},
            },
            game_family="tri_split",
            seed=7,
        )
        assert rec.status == "completed"
        assert rec.payoffs == {"player_1": 100.0, "player_2": 100.0, "player_3": 100.0}
        row = rec.to_game_row()
        assert row["num_players"] == 3
        assert row["player_1_id"] is None  # dyadic shortcut null for N=3
        assert len(row["outcomes_by_seat"]) == 3
    finally:
        unregister_family("tri_split")
        assert "tri_split" not in list_families()
