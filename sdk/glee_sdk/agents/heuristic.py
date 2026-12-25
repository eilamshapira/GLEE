"""Deterministic heuristic baseline strategies and prompt-boundary sanitizers."""

from __future__ import annotations

import copy
import re
from typing import Any

from glee_sdk.agents.base import BaseAgent
from glee_sdk.registry import get_family

MAX_INCOMING_MESSAGE_CHARS = 1000
MAX_OUTGOING_MESSAGE_CHARS = 1000
NOMINAL_HORIZON = 10

_MESSAGE_KEYS = {"message", "seller_message"}
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_message_text(text: Any, max_chars: int = MAX_INCOMING_MESSAGE_CHARS) -> str:
    """Flatten untrusted free-text into a single bounded line of plain text."""
    s = _CONTROL_CHARS.sub(" ", str(text))
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rstrip() + "…"
    return s


def sanitize_state_for_prompt(state: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``state`` with opponent-authored strings bounded."""

    def walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k in _MESSAGE_KEYS and isinstance(v, str) and v:
                    out[k] = sanitize_message_text(v, MAX_INCOMING_MESSAGE_CHARS)
                else:
                    out[k] = walk(v)
            return out
        if isinstance(obj, list):
            return [walk(x) for x in obj]
        return obj

    return walk(copy.deepcopy(state))


def cap_outgoing_message(
    action: dict[str, Any],
    max_chars: int = MAX_OUTGOING_MESSAGE_CHARS,
) -> dict[str, Any]:
    """Bound outgoing message length on ``action`` in place and return it."""
    if isinstance(action, dict) and isinstance(action.get("message"), str) and action["message"]:
        action = dict(action)
        action["message"] = sanitize_message_text(action["message"], max_chars)
    return action


def _horizon_view(state: dict[str, Any]) -> tuple[float, bool]:
    rnd = int(state.get("round", 1))
    if state.get("horizon_known") and "max_rounds" in state:
        max_rounds = int(state["max_rounds"])
        return (rnd - 1) / max(max_rounds - 1, 1), rnd >= max_rounds
    return min((rnd - 1) / max(NOMINAL_HORIZON - 1, 1), 1.0), False


def bargaining_heuristic_action(state: dict[str, Any], player: str) -> dict[str, Any]:
    """Valid deterministic bargaining move using only information visible to ``player``."""
    money = float(state["money_to_divide"])
    complete = bool(state.get("complete_information", True))
    is_p1 = player == "player_1"
    d_self = float(state["delta_1"] if is_p1 else state["delta_2"])
    d_other_raw = state.get("delta_2" if is_p1 else "delta_1")
    d_other = float(d_other_raw) if (complete and d_other_raw is not None) else None
    msgs_allowed = bool(state.get("messages_allowed", True))

    t, last_round = _horizon_view(state)

    def rubinstein_share(ds: float, do: float) -> float:
        denom = 1.0 - ds * do
        if denom <= 1e-9:
            return 0.5
        return min(max((1.0 - do) / denom, 0.0), 1.0)

    if state["phase"] == "offer":
        if complete and d_other is not None:
            share = max(rubinstein_share(d_self, d_other), 0.5)
        else:
            share = 0.6 - 0.1 * t
        share = min(max(share, 0.5), 0.95)
        my_gain = round(money * share, 2)
        rival_gain = round(money - my_gain, 2)
        out: dict[str, Any] = {
            "alice_gain": my_gain if is_p1 else rival_gain,
            "bob_gain": rival_gain if is_p1 else my_gain,
        }
        if msgs_allowed:
            out["message"] = "A fair split given our time costs."
        return out

    offer = state["last_offer"]
    my_gain = float(offer["player_1_gain"] if is_p1 else offer["player_2_gain"])
    if last_round:
        return {"decision": "accept" if my_gain > 0 else "reject"}
    cont_share = rubinstein_share(d_self, d_other) if (complete and d_other is not None) else 0.55
    continuation = money * cont_share * d_self
    return {"decision": "accept" if my_gain >= continuation * 0.95 else "reject"}


def negotiation_heuristic_action(
    state: dict[str, Any],
    player: str,
    valid_actions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Valid deterministic negotiation move respecting protocol options."""
    role = state[f"{player}_role"]
    my_value = float(state[f"{player}_value"])
    rival = "player_2" if player == "player_1" else "player_1"
    complete = bool(state.get("complete_information", True))
    rv = state.get(f"{rival}_value")
    rival_value = float(rv) if (complete and rv is not None) else None
    msgs_allowed = bool(state.get("messages_allowed", True))

    t, last_round = _horizon_view(state)

    def target_price() -> float:
        if role == "seller":
            if rival_value is not None and rival_value > my_value:
                mid = (my_value + rival_value) / 2
                start = my_value + 0.9 * (rival_value - my_value)
                return max(my_value, start - t * (start - mid))
            return my_value * (1.5 - 0.4 * t)
        if rival_value is not None and rival_value < my_value:
            mid = (my_value + rival_value) / 2
            start = my_value - 0.9 * (my_value - rival_value)
            return min(my_value, start + t * (mid - start))
        return my_value * (0.5 + 0.4 * t)

    if state["phase"] == "offer":
        out: dict[str, Any] = {"product_price": round(float(target_price()), 2)}
        if msgs_allowed:
            out["message"] = "Here's my offer."
        return out

    fields = (valid_actions or {}).get("fields", {})
    dec_desc = str(fields.get("decision", ""))
    if "SellToJhon" in dec_desc:
        outside_label = "SellToJhon"
    elif "BuyFromJhon" in dec_desc:
        outside_label = "BuyFromJhon"
    elif state.get("_protocol") == "classic":
        outside_label = "SellToJhon" if role == "seller" else "BuyFromJhon"
    else:
        outside_label = "WalkAway"

    needs_counter = (
        ("product_price" in fields)
        if fields
        else (state.get("_protocol") != "classic" and not last_round)
    )

    price = float(state["last_offer"]["price"])
    surplus = (price - my_value) if role == "seller" else (my_value - price)
    if surplus < 0:
        if last_round:
            return {"decision": outside_label}
        if needs_counter:
            return {"decision": "RejectOffer", "product_price": round(target_price(), 2)}
        return {"decision": "RejectOffer"}
    if last_round:
        return {"decision": "AcceptOffer"}
    target = target_price()
    good_enough = price >= target if role == "seller" else price <= target
    if good_enough:
        return {"decision": "AcceptOffer"}
    if needs_counter:
        return {"decision": "RejectOffer", "product_price": round(target, 2)}
    return {"decision": "RejectOffer"}


def persuasion_heuristic_action(state: dict[str, Any], player: str) -> dict[str, Any]:
    """Valid deterministic persuasion move for both long-living and myopic variants."""
    if state["phase"] == "seller_message":
        quality = state["current_quality"]
        if state["seller_message_type"] == "binary":
            return {"decision": "yes" if quality == "high" else "no"}
        if quality == "high":
            return {"message": "This round's product is high quality — I recommend buying it."}
        return {"message": "A product is available this round at the listed price."}

    price = float(state["product_price"])
    high_value = float(state["v"])
    low_value = float(state["u"])
    p = float(state["p"])
    expected_value = p * high_value + (1.0 - p) * low_value
    return {"decision": "yes" if expected_value >= price else "no"}


def heuristic_action(
    game_family: str,
    state: dict[str, Any],
    player: str,
    valid_actions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch to the registered baseline heuristic for ``game_family``."""
    if game_family == "negotiation":
        return negotiation_heuristic_action(state, player, valid_actions=valid_actions)
    spec = get_family(game_family)
    if spec.heuristic is None:
        raise ValueError(f"No heuristic registered for game family: {game_family!r}")
    return spec.heuristic(state, player)


class HeuristicAgent(BaseAgent):
    """Built-in concession/expected-value heuristic agent playable across all GLEE families."""

    kind: str = "rule_based"

    def __init__(self, agent_id: str = "heuristic"):
        super().__init__(agent_id=agent_id)

    def act(self, game: dict[str, Any]) -> dict[str, Any]:
        self._set_telemetry({"move_source": "rule_based"})
        return heuristic_action(
            game["game_family"],
            game["game_state"],
            game["your_player"],
            valid_actions=game.get("valid_actions"),
        )


class SimpleAgent(BaseAgent):
    """Simple 50/50 split and fixed-markup agent matching ``examples/simple_agent.py``."""

    kind: str = "rule_based"

    def __init__(self, agent_id: str = "simple_agent"):
        super().__init__(agent_id=agent_id)

    def act(self, game: dict[str, Any]) -> dict[str, Any]:
        self._set_telemetry({"move_source": "rule_based"})
        family = game["game_family"]
        actions = game["valid_actions"]
        state = game["game_state"]

        if family == "bargaining":
            money = state["money_to_divide"]
            if actions["type"] == "offer":
                half = money / 2
                return {"alice_gain": half, "bob_gain": half, "message": "Fair split?"}
            my_gain = state["last_offer"][f"{state['current_player']}_gain"]
            return {"decision": "accept" if my_gain >= money * 0.4 else "reject"}

        if family == "negotiation":
            me = state["current_player"]
            role = state[f"{me}_role"]
            my_value = state[f"{me}_value"]
            if actions["type"] == "offer":
                mult = 1.5 if role == "seller" else 0.7
                return {"product_price": round(my_value * mult, 2), "message": "Fair offer"}
            offer_price = state["last_offer"]["price"]
            profitable = (offer_price <= my_value) if role == "buyer" else (offer_price >= my_value)
            if profitable:
                return {"decision": "AcceptOffer"}
            counter = round(my_value * (0.8 if role == "buyer" else 1.3), 2)
            if "product_price" in actions.get("fields", {}):
                return {"decision": "RejectOffer", "product_price": counter}
            return {"decision": "RejectOffer"}

        if family == "persuasion":
            if actions["type"] == "seller_message":
                return {"message": "This is a great product, I highly recommend it!"}
            if actions["type"] == "seller_recommendation":
                return {"decision": "yes"}
            expected = state["p"] * state["v"] + (1 - state["p"]) * state["u"]
            return {"decision": "yes" if expected > state["product_price"] else "no"}

        return heuristic_action(family, state, game["your_player"], valid_actions=actions)
