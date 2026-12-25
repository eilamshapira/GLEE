"""GLEE game engines and default family registrations."""

from __future__ import annotations

from typing import Any

from glee_sdk.engine.bargaining import BargainingEngine
from glee_sdk.engine.base import (
    EventEngine,
    GameEngine,
    HORIZON_DISCLOSURE_MAX,
    MAX_AMOUNT,
    MAX_MESSAGE_LEN,
    RANDOM_STOP_FROM,
    RANDOM_STOP_PROB,
    SimultaneousStageEngine,
    TurnBasedEngine,
    draw_hidden_horizon,
    horizon_known,
    parse_amount,
    strip_internal_keys,
)
from glee_sdk.engine.negotiation import NegotiationEngine
from glee_sdk.engine.persuasion import PersuasionEngine


def register_builtin_families() -> None:
    """Register the three canonical GLEE game families in ``glee_sdk.registry``."""
    from glee_sdk.agents.heuristic import (
        bargaining_heuristic_action,
        negotiation_heuristic_action,
        persuasion_heuristic_action,
    )
    from glee_sdk.configs import (
        BARGAINING_GRID,
        NEGOTIATION_GRID,
        PERSUASION_GRID,
        PERSUASION_PAPER_GRID,
        negotiation_is_competition_playable,
    )
    from glee_sdk.metrics.equilibrium import (
        score_bargaining_spe_events,
        score_persuasion_equilibrium_events,
    )
    from glee_sdk.metrics.outcomes import (
        bargaining_outcomes,
        negotiation_outcomes,
        persuasion_outcomes,
    )
    from glee_sdk.registry import FamilySpec, register_family

    def _neg_filter(cfg: dict[str, Any], preset: str) -> bool:
        if preset == "competition":
            return negotiation_is_competition_playable(cfg)
        return True

    register_family(
        FamilySpec(
            name="bargaining",
            engine=BargainingEngine,
            grids={"competition": BARGAINING_GRID, "paper": BARGAINING_GRID},
            strict_keys=True,
            roles={"player_1": "alice", "player_2": "bob"},
            outcome_metrics=bargaining_outcomes,
            equilibrium_metrics=score_bargaining_spe_events,
            heuristic=bargaining_heuristic_action,
        )
    )
    register_family(
        FamilySpec(
            name="negotiation",
            engine=NegotiationEngine,
            grids={"competition": NEGOTIATION_GRID, "paper": NEGOTIATION_GRID},
            config_filter=_neg_filter,
            strict_keys=True,
            roles={"player_1": "seller", "player_2": "buyer"},
            outcome_metrics=negotiation_outcomes,
            equilibrium_metrics=None,
            heuristic=negotiation_heuristic_action,
        )
    )
    register_family(
        FamilySpec(
            name="persuasion",
            engine=PersuasionEngine,
            grids={
                "competition": PERSUASION_GRID,
                "paper": PERSUASION_PAPER_GRID,
            },
            default_extensions={
                "is_buyer_know_p": True,
            },
            pinned_extensions={
                "allow_buyer_message": False,
            },
            strict_keys=True,
            roles={"player_1": "seller", "player_2": "buyer"},
            outcome_metrics=persuasion_outcomes,
            equilibrium_metrics=score_persuasion_equilibrium_events,
            heuristic=persuasion_heuristic_action,
        )
    )


__all__ = [
    "BargainingEngine",
    "EventEngine",
    "GameEngine",
    "HORIZON_DISCLOSURE_MAX",
    "MAX_AMOUNT",
    "MAX_MESSAGE_LEN",
    "NegotiationEngine",
    "PersuasionEngine",
    "RANDOM_STOP_FROM",
    "RANDOM_STOP_PROB",
    "SimultaneousStageEngine",
    "TurnBasedEngine",
    "draw_hidden_horizon",
    "horizon_known",
    "parse_amount",
    "register_builtin_families",
    "strip_internal_keys",
]
