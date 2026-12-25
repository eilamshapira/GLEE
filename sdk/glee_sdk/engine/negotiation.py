"""State machine for GLEE bilateral price negotiation games."""

from __future__ import annotations

import copy
import random
from typing import Any

from glee_sdk.engine.base import (
    MAX_AMOUNT,
    MAX_MESSAGE_LEN,
    TurnBasedEngine,
    draw_hidden_horizon,
    horizon_known,
    parse_amount,
    strip_internal_keys,
)
from glee_sdk.engine.prompts import render_naturalistic_negotiation_prompt


class NegotiationEngine(TurnBasedEngine):
    """Alternating price negotiation engine (player_1 = seller, player_2 = buyer).

    Supports all 576 configurations in the GLEE parameterization, under both
    ``protocol="platform"`` (default: atomic ``RejectOffer`` + counteroffer,
    unified ``WalkAway``, memoryless geometric termination on undisclosed horizons)
    and ``protocol="classic"`` (two-step reject then counteroffer, role-specific
    outside options ``SellToJhon``/``BuyFromJhon``, and 99-round silent cap).
    """

    @classmethod
    def roles(cls, config: dict[str, Any]) -> dict[str, str]:
        return {"player_1": "seller", "player_2": "buyer"}

    @staticmethod
    def _protocol(state_or_cfg: dict[str, Any]) -> str:
        return str(state_or_cfg.get("_protocol") or state_or_cfg.get("protocol") or "platform")

    @staticmethod
    def _framing(state_or_cfg: dict[str, Any]) -> str:
        return str(state_or_cfg.get("_framing") or state_or_cfg.get("framing") or "canonical")

    @staticmethod
    def _outside_label(state: dict[str, Any], player: str) -> str:
        if NegotiationEngine._protocol(state) == "classic":
            return "SellToJhon" if state[f"{player}_role"] == "seller" else "BuyFromJhon"
        return "WalkAway"

    @staticmethod
    def _is_two_step(state: dict[str, Any]) -> bool:
        return NegotiationEngine._protocol(state) == "classic"

    @staticmethod
    def create_initial_state(
        config: dict[str, Any],
        rng: Any = random,
    ) -> dict[str, Any]:
        from glee_sdk.configs import canonical_config_dict

        canonical_config_dict(config, game_family="negotiation")
        protocol = NegotiationEngine._protocol(config)
        framing = NegotiationEngine._framing(config)
        scale = config["product_price_order"]
        known = horizon_known(config["max_rounds"])
        if known or protocol == "classic":
            realized_cap = int(config["max_rounds"])
        else:
            realized_cap = draw_hidden_horizon(rng)

        state: dict[str, Any] = {
            "game_family": "negotiation",
            "round": 1,
            "max_rounds": realized_cap,
            "horizon_known": known,
            "phase": "offer",
            "current_player": "player_1",
            "player_1_role": "seller",
            "player_2_role": "buyer",
            "player_1_value": config["seller_value"] * scale,
            "player_2_value": config["buyer_value"] * scale,
            "complete_information": config["complete_information"],
            "messages_allowed": config["messages_allowed"],
            "last_offer": None,
            "history": [],
            "result": None,
        }
        if protocol != "platform":
            state["_protocol"] = protocol
        if framing != "canonical":
            state["_framing"] = framing
        return state

    @staticmethod
    def _rival(player: str) -> str:
        return "player_2" if player == "player_1" else "player_1"

    @staticmethod
    def _role(state: dict[str, Any], player: str) -> str:
        return state[f"{player}_role"]

    @staticmethod
    def _can_counter(state: dict[str, Any]) -> bool:
        return state["round"] < state["max_rounds"]

    @staticmethod
    def get_valid_actions(state: dict[str, Any], player: str) -> dict[str, Any]:
        if state["phase"] == "completed":
            return {"type": "none", "fields": {}}

        if player != state["current_player"]:
            return {"type": "wait", "fields": {}}

        if state["phase"] == "offer":
            fields: dict[str, str] = {"product_price": "number (your proposed price)"}
            if state["messages_allowed"]:
                fields["message"] = "string (optional message)"
            return {"type": "offer", "fields": fields}

        if state["phase"] == "decision":
            outside = NegotiationEngine._outside_label(state, player)
            two_step = NegotiationEngine._is_two_step(state)
            if two_step:
                return {
                    "type": "decision",
                    "fields": {
                        "decision": f"'AcceptOffer', 'RejectOffer', or '{outside}'",
                    },
                }
            if not NegotiationEngine._can_counter(state) and state["horizon_known"]:
                return {
                    "type": "decision",
                    "fields": {
                        "decision": (
                            f"'AcceptOffer', 'RejectOffer', or '{outside}' "
                            "(no counteroffer possible — rejecting ends the negotiation)"
                        ),
                        "message": "string (optional)",
                    },
                }
            return {
                "type": "decision",
                "fields": {
                    "decision": f"'AcceptOffer', 'RejectOffer', or '{outside}'",
                    "product_price": "number (required if RejectOffer - your counteroffer)",
                    "message": "string (optional)",
                },
            }

        return {"type": "none", "fields": {}}

    @staticmethod
    def validate_move(
        state: dict[str, Any],
        player: str,
        move: dict[str, Any],
    ) -> tuple[bool, str]:
        if player != state["current_player"]:
            return False, "It is not your turn"

        if state["phase"] == "completed":
            return False, "Game is already over"

        if not isinstance(move, dict):
            return False, "Move must be a dictionary"

        if state["phase"] == "offer":
            if "product_price" not in move:
                return False, "Offer must include 'product_price'"
            try:
                price = parse_amount(move["product_price"])
            except (ValueError, TypeError):
                return False, "product_price must be a number"
            if price < 0:
                return False, "Price cannot be negative"
            if price > MAX_AMOUNT:
                return False, "Price is unreasonably large"
            msg_val = move.get("message", "")
            if msg_val is not None and len(str(msg_val)) > MAX_MESSAGE_LEN:
                return False, f"Message must be at most {MAX_MESSAGE_LEN} characters"
            return True, ""

        if state["phase"] == "decision":
            raw_dec = move.get("decision", "")
            if not isinstance(raw_dec, str):
                return False, "Decision must be a string"
            decision = raw_dec.strip()
            outside = NegotiationEngine._outside_label(state, player)
            valid_decisions = {"AcceptOffer", "RejectOffer", outside}
            if NegotiationEngine._protocol(state) == "classic":
                # Accept clean spelling and generic DealWithJhon aliases under classic
                alt = "SellToJohn" if outside == "SellToJhon" else "BuyFromJohn"
                valid_decisions.update({alt, "DealWithJhon", "DealWithJohn"})

            if decision not in valid_decisions:
                return False, f"Decision must be one of: {', '.join(sorted(valid_decisions))}"

            two_step = NegotiationEngine._is_two_step(state)
            counter_expected = (not two_step) and (
                NegotiationEngine._can_counter(state) or not state["horizon_known"]
            )
            if decision == "RejectOffer" and counter_expected:
                if "product_price" not in move:
                    return False, "Counteroffer must include 'product_price'"
                try:
                    counter = parse_amount(move["product_price"])
                except (ValueError, TypeError):
                    return False, "product_price must be a number"
                if counter < 0:
                    return False, "Price cannot be negative"
                if counter > MAX_AMOUNT:
                    return False, "Price is unreasonably large"

            msg_val = move.get("message", "")
            if msg_val is not None and len(str(msg_val)) > MAX_MESSAGE_LEN:
                return False, f"Message must be at most {MAX_MESSAGE_LEN} characters"

            return True, ""

        return False, "Invalid game phase"

    @classmethod
    def sanitize_public_action(
        cls,
        state: dict[str, Any],
        actor: str,
        action: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None]:
        if state["phase"] == "offer":
            clean: dict[str, Any] = {"product_price": parse_amount(action["product_price"])}
            if state["messages_allowed"]:
                raw_msg = action.get("message")
                if isinstance(raw_msg, str) and raw_msg.strip():
                    msg = raw_msg.strip()
                    clean["message"] = msg
                    return clean, msg
            return clean, None

        decision = str(action["decision"]).strip()
        if cls._protocol(state) == "classic" and decision in ("DealWithJhon", "DealWithJohn"):
            decision = cls._outside_label(state, actor)
        clean_dec: dict[str, Any] = {"decision": decision}
        if decision == "RejectOffer" and "product_price" in action and not cls._is_two_step(state):
            clean_dec["product_price"] = parse_amount(action["product_price"])
        if state["messages_allowed"] and decision == "RejectOffer" and cls._can_counter(state) and not cls._is_two_step(state):
            raw_msg = action.get("message")
            if isinstance(raw_msg, str) and raw_msg.strip():
                msg = raw_msg.strip()
                clean_dec["message"] = msg
                return clean_dec, msg
        return clean_dec, None

    @staticmethod
    def apply_move(
        state: dict[str, Any],
        player: str,
        move: dict[str, Any],
        response_time_ms: int | None = None,
    ) -> dict[str, Any]:
        state = copy.deepcopy(state)

        if state["phase"] == "offer":
            price = parse_amount(move["product_price"])
            offer = {
                "price": price,
                "message": str(move.get("message", "")) if state["messages_allowed"] and move.get("message") else "",
                "from_player": player,
                "round": state["round"],
            }
            state["last_offer"] = offer
            state["phase"] = "decision"
            state["current_player"] = NegotiationEngine._rival(player)

        elif state["phase"] == "decision":
            decision = str(move["decision"]).strip()
            if NegotiationEngine._protocol(state) == "classic":
                if decision in ("DealWithJhon", "DealWithJohn"):
                    decision = NegotiationEngine._outside_label(state, player)
                is_outside = decision in ("SellToJhon", "BuyFromJhon", "SellToJohn", "BuyFromJohn")
            else:
                is_outside = decision == "WalkAway"
            round_entry: dict[str, Any] = {
                "round": state["round"],
                "offer": state["last_offer"],
                "decision": decision,
                "decided_by": player,
                "response_time_ms": response_time_ms,
            }

            if decision == "AcceptOffer":
                price = state["last_offer"]["price"]
                seller_val = state["player_1_value"]
                buyer_val = state["player_2_value"]
                state["result"] = {
                    "player_1_payoff": round(price - seller_val, 2),
                    "player_2_payoff": round(buyer_val - price, 2),
                    "outcome": "agreement",
                    "agreed_price": price,
                    "agreed_round": state["round"],
                }
                state["phase"] = "completed"

            elif is_outside:
                state["result"] = {
                    "player_1_payoff": 0,
                    "player_2_payoff": 0,
                    "outcome": "walked_away",
                    "walked_away_by": player,
                }
                state["phase"] = "completed"

            elif decision == "RejectOffer":
                if not NegotiationEngine._can_counter(state):
                    if "product_price" in move:
                        round_entry["counteroffer"] = parse_amount(move["product_price"])
                    state["result"] = {
                        "player_1_payoff": 0,
                        "player_2_payoff": 0,
                        "outcome": "no_deal",
                    }
                    state["phase"] = "completed"
                elif NegotiationEngine._is_two_step(state) and "product_price" not in move:
                    state["round"] += 1
                    state["last_offer"] = None
                    state["phase"] = "offer"
                    state["current_player"] = player
                else:
                    price = parse_amount(move["product_price"])
                    round_entry["counteroffer"] = price
                    state["round"] += 1
                    state["last_offer"] = {
                        "price": price,
                        "message": str(move.get("message", "")) if state["messages_allowed"] and move.get("message") else "",
                        "from_player": player,
                        "round": state["round"],
                    }
                    state["phase"] = "decision"
                    state["current_player"] = NegotiationEngine._rival(player)

            state["history"].append(round_entry)

        return state

    @staticmethod
    def record_unanswered_on_timeout(state: dict[str, Any]) -> dict[str, Any]:
        state = copy.deepcopy(state)
        if state["phase"] == "completed":
            return state
        offer = state.get("last_offer")
        state["history"].append(
            {
                "round": state["round"],
                "offer": offer,
                "decision": "timeout",
                "decided_by": NegotiationEngine._rival(offer["from_player"]) if offer else None,
                "timed_out_by": state["current_player"],
                "response_time_ms": None,
            }
        )
        return state

    @staticmethod
    def get_player_view(state: dict[str, Any], player: str) -> dict[str, Any]:
        view = strip_internal_keys(copy.deepcopy(state))
        if view["phase"] != "completed":
            view.pop("result", None)
        if not state["horizon_known"]:
            view.pop("max_rounds", None)
        if not state["complete_information"]:
            rival = NegotiationEngine._rival(player)
            view.pop(f"{rival}_value", None)
        return view

    @staticmethod
    def get_player_config(config: dict[str, Any], player: str) -> dict[str, Any]:
        pub = {
            k: config[k]
            for k in ("complete_information", "messages_allowed")
            if k in config
        }
        pub["horizon_known"] = horizon_known(config["max_rounds"])
        if pub["horizon_known"]:
            pub["max_rounds"] = config["max_rounds"]
        scale = config["product_price_order"]
        own = "seller_value" if player == "player_1" else "buyer_value"
        rival = "buyer_value" if player == "player_1" else "seller_value"
        pub[own] = config[own] * scale
        if config["complete_information"]:
            pub[rival] = config[rival] * scale
        return pub

    @staticmethod
    def is_game_over(state: dict[str, Any]) -> bool:
        return state["phase"] == "completed"

    @staticmethod
    def get_result(state: dict[str, Any]) -> dict[str, Any]:
        if state["result"] is None:
            return {"player_1_payoff": 0, "player_2_payoff": 0, "outcome": "no_deal"}
        return state["result"]

    @staticmethod
    def generate_prompt(state: dict[str, Any], player: str) -> str:
        outside = NegotiationEngine._outside_label(state, player)
        two_step = NegotiationEngine._is_two_step(state)
        if NegotiationEngine._framing(state) == "naturalistic_business":
            return render_naturalistic_negotiation_prompt(
                state,
                player,
                outside_label=outside,
                two_step_counter=two_step,
            )

        role = NegotiationEngine._role(state, player)
        rival = NegotiationEngine._rival(player)
        rival_role = NegotiationEngine._role(state, rival)
        my_value = state[f"{player}_value"]
        show_horizon = state["horizon_known"]
        max_rounds = state["max_rounds"]
        can_counter = NegotiationEngine._can_counter(state) or not show_horizon

        lines = []
        if role == "seller":
            lines.append(
                f"You are a seller. Your product is worth at least ${my_value:,.2f} to you."
            )
            lines.append("You want to sell it for as high a price as possible.")
        else:
            lines.append(
                f"You are a buyer. The product is worth at most ${my_value:,.2f} to you."
            )
            lines.append("You want to buy it for as low a price as possible.")

        if state["complete_information"]:
            rival_value = state[f"{rival}_value"]
            lines.append(f"The {rival_role}'s valuation is ${rival_value:,.2f}.")

        lines.append(
            f"You can walk away at any time by choosing '{outside}' "
            f"(you and the {rival_role} both get $0 profit)."
        )
        if show_horizon:
            if max_rounds == 1:
                lines.append(
                    "This is a single-round negotiation: there is one offer, and no "
                    "counteroffer is possible."
                )
            else:
                lines.append(f"The negotiation lasts up to {max_rounds} rounds.")
            lines.append(f"If no agreement after {max_rounds} rounds, both get $0.")
        else:
            lines.append(
                "There is no limit on the number of rounds: the negotiation continues "
                "as long as offers keep being rejected."
            )
            lines.append("If no agreement is ever reached, both get $0.")
        lines.append("")

        current_round = state["round"]
        lines.append(
            f"Round {current_round} of {max_rounds}." if show_horizon else f"Round {current_round}."
        )

        if state["history"]:
            lines.append("")
            lines.append("Previous rounds:")
            for entry in state["history"]:
                offer = entry["offer"]
                from_role = NegotiationEngine._role(state, offer["from_player"])
                line = f"  Round {entry['round']}: {from_role} offered ${offer['price']:,.2f}"
                if offer.get("message"):
                    line += f' ("{offer["message"]}")'
                line += f" → {entry['decision']}"
                if entry.get("counteroffer") is not None:
                    line += f" (counter: ${entry['counteroffer']:,.2f})"
                lines.append(line)

        lines.append("")

        if state["phase"] == "offer" and state["current_player"] == player:
            msg_field = ', "message": "your message"' if state["messages_allowed"] else ""
            lines.append("It's your turn to make a price offer.")
            lines.append(f'Respond with JSON: {{"product_price": amount{msg_field}}}')

        elif state["phase"] == "decision" and state["current_player"] == player:
            offer = state["last_offer"]
            from_role = NegotiationEngine._role(state, offer["from_player"])
            lines.append(f"The {from_role} offered ${offer['price']:,.2f}.")
            if offer.get("message"):
                lines.append(f'Message: "{offer["message"]}"')
            lines.append("")
            lines.append("Your options:")
            lines.append('  {"decision": "AcceptOffer"} - accept the price')
            msg_field = ', "message": "msg"' if state["messages_allowed"] else ""
            if two_step:
                lines.append('  {"decision": "RejectOffer"} - reject and proceed to next round')
            elif can_counter:
                lines.append(
                    f'  {{"decision": "RejectOffer", "product_price": your_counter{msg_field}}} '
                    f"- reject and counter"
                )
            else:
                lines.append(
                    '  {"decision": "RejectOffer"} - reject; no counteroffer is possible, '
                    "so this ends the negotiation (both get $0)"
                )
            lines.append(f'  {{"decision": "{outside}"}} - walk away (both get $0)')

        return "\n".join(lines)
