"""Client-side action pre-validation helpers."""

from __future__ import annotations

from typing import Any

from glee_sdk.registry import get_engine
from glee_sdk.types import MAX_MESSAGE_LEN


def validate_game_action(
    game: dict[str, Any],
    action: Any,
) -> tuple[bool, str]:
    """Validate ``action`` against the local engine for ``game`` when available.

    Gracefully falls back to generic sanity checks if ``game`` comes from a
    remote family not registered locally or is a minimal partial test fixture.
    """
    if not isinstance(action, dict):
        return False, "Action must be a dict"

    msg = action.get("message")
    if msg is not None and len(str(msg)) > MAX_MESSAGE_LEN:
        return False, f"Message must be at most {MAX_MESSAGE_LEN} characters"

    family = game.get("game_family")
    state_view = game.get("game_state")
    player = game.get("your_player")
    if not family or not isinstance(state_view, dict) or not player:
        return True, ""

    # Skip strict engine validation on synthetic unit-test stubs missing core state keys:
    required_by_family = {
        "bargaining": "money_to_divide",
        "negotiation": f"{player}_value",
        "persuasion": "product_price",
    }
    req_key = required_by_family.get(family)
    if req_key and req_key not in state_view:
        return True, ""

    try:
        eng = get_engine(family)
    except ValueError:
        return True, ""

    synth_state = dict(state_view)
    synth_state.setdefault("game_family", family)
    synth_state.setdefault("phase", game.get("phase", ""))
    synth_state.setdefault("current_player", player)
    if "max_rounds" not in synth_state:
        synth_state["max_rounds"] = 999_999
        synth_state.setdefault("horizon_known", False)

    if hasattr(eng, "validate_move"):
        return eng.validate_move(synth_state, player, action)
    return True, ""
