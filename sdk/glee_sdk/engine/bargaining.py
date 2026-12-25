"""State machine for GLEE bargaining games (alternating-offers surplus division)."""

from __future__ import annotations

import copy
import random
from typing import Any

from glee_sdk.engine.base import (
    MAX_MESSAGE_LEN,
    TurnBasedEngine,
    draw_hidden_horizon,
    horizon_known,
    parse_amount,
    strip_internal_keys,
)
from glee_sdk.engine.prompts import render_naturalistic_bargaining_prompt


class BargainingEngine(TurnBasedEngine):
    """Alternating-offers discounted bargaining engine (Alice = player_1, Bob = player_2).

    Supports both ``protocol="platform"`` (default: includes ``walkaway`` and
    memoryless geometric termination on undisclosed horizons) and ``protocol="classic"``
    (strict ``accept``/``reject`` action set and silent 99-round cap), as well as
    ``framing="canonical"`` and ``framing="naturalistic_business"``.
    """

    PLAYER_1_NAME = "Alice"
    PLAYER_2_NAME = "Bob"

    @classmethod
    def roles(cls, config: dict[str, Any]) -> dict[str, str]:
        return {"player_1": "alice", "player_2": "bob"}

    @staticmethod
    def _protocol(state_or_cfg: dict[str, Any]) -> str:
        return str(state_or_cfg.get("_protocol") or state_or_cfg.get("protocol") or "platform")

    @staticmethod
    def _framing(state_or_cfg: dict[str, Any]) -> str:
        return str(state_or_cfg.get("_framing") or state_or_cfg.get("framing") or "canonical")

    @staticmethod
    def _allow_walkaway(state_or_cfg: dict[str, Any]) -> bool:
        return BargainingEngine._protocol(state_or_cfg) != "classic"

    @staticmethod
    def create_initial_state(
        config: dict[str, Any],
        rng: Any = random,
    ) -> dict[str, Any]:
        from glee_sdk.configs import canonical_config_dict

        canonical_config_dict(config, game_family="bargaining")
        protocol = BargainingEngine._protocol(config)
        framing = BargainingEngine._framing(config)
        known = horizon_known(config["max_rounds"])
        if known:
            realized_cap = int(config["max_rounds"])
        elif protocol == "classic":
            realized_cap = int(config["max_rounds"])
        else:
            realized_cap = draw_hidden_horizon(rng)

        state: dict[str, Any] = {
            "game_family": "bargaining",
            "round": 1,
            "max_rounds": realized_cap,
            "horizon_known": known,
            "phase": "offer",
            "current_player": "player_1",
            "proposer": "player_1",
            "money_to_divide": config["money_to_divide"],
            "delta_1": config["delta_1"],
            "delta_2": config["delta_2"],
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
    def _player_name(player: str) -> str:
        return (
            BargainingEngine.PLAYER_1_NAME
            if player == "player_1"
            else BargainingEngine.PLAYER_2_NAME
        )

    @staticmethod
    def _rival(player: str) -> str:
        return "player_2" if player == "player_1" else "player_1"

    @staticmethod
    def _discount_factor(state: dict[str, Any], round_num: int) -> tuple[float, float]:
        d1 = state["delta_1"] ** (round_num - 1)
        d2 = state["delta_2"] ** (round_num - 1)
        return d1, d2

    @staticmethod
    def get_valid_actions(state: dict[str, Any], player: str) -> dict[str, Any]:
        if state["phase"] == "completed":
            return {"type": "none", "fields": {}}

        if player != state["current_player"]:
            return {"type": "wait", "fields": {}}

        p1_name = BargainingEngine.PLAYER_1_NAME.lower()
        p2_name = BargainingEngine.PLAYER_2_NAME.lower()

        if state["phase"] == "offer":
            fields: dict[str, str] = {
                f"{p1_name}_gain": "number (your proposed amount for Alice)",
                f"{p2_name}_gain": "number (your proposed amount for Bob)",
            }
            if state["messages_allowed"]:
                fields["message"] = "string (optional message to opponent)"
            return {"type": "offer", "fields": fields}

        if state["phase"] == "decision":
            if BargainingEngine._allow_walkaway(state):
                return {
                    "type": "decision",
                    "fields": {
                        "decision": (
                            "'accept', 'reject', or 'walkaway' "
                            "(leave the bargaining — the money is not divided, both get $0)"
                        )
                    },
                }
            return {
                "type": "decision",
                "fields": {"decision": "'accept' or 'reject'"},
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

        p1_name = BargainingEngine.PLAYER_1_NAME.lower()
        p2_name = BargainingEngine.PLAYER_2_NAME.lower()

        if state["phase"] == "offer":
            if f"{p1_name}_gain" not in move or f"{p2_name}_gain" not in move:
                return False, f"Offer must include '{p1_name}_gain' and '{p2_name}_gain'"

            try:
                p1_gain = parse_amount(move[f"{p1_name}_gain"])
                p2_gain = parse_amount(move[f"{p2_name}_gain"])
            except (ValueError, TypeError):
                return False, "Gains must be numbers"

            if p1_gain < 0 or p2_gain < 0:
                return False, "Gains cannot be negative"

            total = p1_gain + p2_gain
            money = state["money_to_divide"]
            if abs(total - money) > 0.01:
                return False, f"Gains must sum to {money}, got {total}"

            msg_val = move.get("message", "")
            if msg_val is not None and len(str(msg_val)) > MAX_MESSAGE_LEN:
                return False, f"Message must be at most {MAX_MESSAGE_LEN} characters"

            return True, ""

        if state["phase"] == "decision":
            raw_dec = move.get("decision", "")
            if not isinstance(raw_dec, str):
                return False, "Decision must be a string"
            decision = raw_dec.lower().strip()
            allowed = ("accept", "reject", "walkaway") if BargainingEngine._allow_walkaway(state) else ("accept", "reject")
            if decision not in allowed:
                if len(allowed) == 3:
                    return False, "Decision must be 'accept', 'reject', or 'walkaway'"
                return False, "Decision must be 'accept' or 'reject'"
            return True, ""

        return False, "Invalid game phase"

    @classmethod
    def sanitize_public_action(
        cls,
        state: dict[str, Any],
        actor: str,
        action: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None]:
        p1_name = cls.PLAYER_1_NAME.lower()
        p2_name = cls.PLAYER_2_NAME.lower()
        if state["phase"] == "offer":
            p1_gain = parse_amount(action[f"{p1_name}_gain"])
            p2_gain = parse_amount(action[f"{p2_name}_gain"])
            clean: dict[str, Any] = {
                f"{p1_name}_gain": p1_gain,
                f"{p2_name}_gain": p2_gain,
            }
            if state["messages_allowed"]:
                raw_msg = action.get("message")
                if isinstance(raw_msg, str) and raw_msg.strip():
                    msg = raw_msg.strip()
                    clean["message"] = msg
                    return clean, msg
            return clean, None
        decision = str(action["decision"]).lower().strip()
        return {"decision": decision}, None

    @staticmethod
    def apply_move(
        state: dict[str, Any],
        player: str,
        move: dict[str, Any],
        response_time_ms: int | None = None,
    ) -> dict[str, Any]:
        state = copy.deepcopy(state)

        p1_name = BargainingEngine.PLAYER_1_NAME.lower()
        p2_name = BargainingEngine.PLAYER_2_NAME.lower()

        if state["phase"] == "offer":
            p1_gain = parse_amount(move[f"{p1_name}_gain"])
            p2_gain = parse_amount(move[f"{p2_name}_gain"])

            offer = {
                "player_1_gain": p1_gain,
                "player_2_gain": p2_gain,
                "message": str(move.get("message", "")) if state["messages_allowed"] and move.get("message") else "",
                "proposer": state["proposer"],
                "round": state["round"],
            }
            state["last_offer"] = offer
            state["phase"] = "decision"
            state["current_player"] = BargainingEngine._rival(state["proposer"])

        elif state["phase"] == "decision":
            decision = str(move["decision"]).lower().strip()
            round_entry = {
                "round": state["round"],
                "proposer": state["proposer"],
                "offer": state["last_offer"],
                "decision": decision,
                "response_time_ms": response_time_ms,
            }
            state["history"].append(round_entry)

            if decision == "walkaway":
                state["result"] = {
                    "player_1_payoff": 0,
                    "player_2_payoff": 0,
                    "outcome": "walked_away",
                    "walked_away_by": player,
                }
                state["phase"] = "completed"

            elif decision == "accept":
                d1, d2 = BargainingEngine._discount_factor(state, state["round"])
                offer = state["last_offer"]
                state["result"] = {
                    "player_1_payoff": round(offer["player_1_gain"] * d1, 2),
                    "player_2_payoff": round(offer["player_2_gain"] * d2, 2),
                    "outcome": "agreement",
                    "agreed_round": state["round"],
                    "agreed_player_1_gain": offer["player_1_gain"],
                    "agreed_player_2_gain": offer["player_2_gain"],
                }
                state["phase"] = "completed"

            elif decision == "reject":
                if state["round"] >= state["max_rounds"]:
                    state["result"] = {
                        "player_1_payoff": 0,
                        "player_2_payoff": 0,
                        "outcome": "no_deal",
                    }
                    state["phase"] = "completed"
                else:
                    state["round"] += 1
                    state["proposer"] = BargainingEngine._rival(state["proposer"])
                    state["current_player"] = state["proposer"]
                    state["phase"] = "offer"
                    state["last_offer"] = None

        return state

    @staticmethod
    def record_unanswered_on_timeout(state: dict[str, Any]) -> dict[str, Any]:
        state = copy.deepcopy(state)
        if state["phase"] == "completed":
            return state
        state["history"].append(
            {
                "round": state["round"],
                "proposer": state["proposer"],
                "offer": state.get("last_offer"),
                "decision": "timeout",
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
            if player == "player_1":
                view.pop("delta_2", None)
            else:
                view.pop("delta_1", None)
        return view

    @staticmethod
    def get_player_config(config: dict[str, Any], player: str) -> dict[str, Any]:
        pub = {
            k: config[k]
            for k in ("money_to_divide", "complete_information", "messages_allowed")
            if k in config
        }
        pub["horizon_known"] = horizon_known(config["max_rounds"])
        if pub["horizon_known"]:
            pub["max_rounds"] = config["max_rounds"]
        own = "delta_1" if player == "player_1" else "delta_2"
        rival = "delta_2" if player == "player_1" else "delta_1"
        if own in config:
            pub[own] = config[own]
        if config.get("complete_information", True) and rival in config:
            pub[rival] = config[rival]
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
        allow_walk = BargainingEngine._allow_walkaway(state)
        if BargainingEngine._framing(state) == "naturalistic_business":
            return render_naturalistic_bargaining_prompt(
                state,
                player,
                allow_walkaway=allow_walk,
            )

        name = BargainingEngine._player_name(player)
        rival = BargainingEngine._player_name(BargainingEngine._rival(player))
        money = state["money_to_divide"]
        show_horizon = state["horizon_known"]
        max_rounds = state["max_rounds"]

        my_delta = state["delta_1"] if player == "player_1" else state["delta_2"]
        rival_delta = state["delta_2"] if player == "player_1" else state["delta_1"]

        lines = [
            f"You are {name}, negotiating with {rival} over how to divide ${money:,.0f}.",
        ]
        if show_horizon:
            lines.append(f"The game lasts up to {max_rounds} rounds.")
        else:
            lines.append(
                "There is no limit on the number of rounds: the game continues as long "
                "as offers keep being rejected."
            )

        if my_delta < 1.0:
            loss_pct = round((1 - my_delta) * 100, 1)
            lines.append(
                f"Each round, {loss_pct}% inflation erodes your share "
                f"(its value is multiplied by {my_delta} per round)."
            )
        if state["complete_information"] and rival_delta < 1.0:
            rival_loss = round((1 - rival_delta) * 100, 1)
            lines.append(
                f"{rival}'s share faces {rival_loss}% inflation per round "
                f"(multiplied by {rival_delta} per round)."
            )

        if allow_walk:
            lines.append(
                f"When responding to an offer you can also leave the bargaining by "
                f"choosing 'walkaway' — the money is not divided, and you and {rival} "
                f"both get $0."
            )
        if show_horizon:
            lines.append(f"If no agreement is reached after {max_rounds} rounds, both players get $0.")
        else:
            lines.append("If you never reach an agreement, both players get $0.")
        lines.append("")

        current_round = state["round"]
        lines.append(f"Round {current_round} of {max_rounds}." if show_horizon else f"Round {current_round}.")

        d1, d2 = BargainingEngine._discount_factor(state, current_round)
        my_d = d1 if player == "player_1" else d2
        if my_d < 1.0:
            lines.append(
                f"Due to inflation, your effective value is now "
                f"{my_d:.2%} of the agreed amount."
            )

        if state["history"]:
            lines.append("")
            lines.append("Previous rounds:")
            for entry in state["history"]:
                prop_name = BargainingEngine._player_name(entry["proposer"])
                offer = entry["offer"]
                p1n = BargainingEngine.PLAYER_1_NAME
                p2n = BargainingEngine.PLAYER_2_NAME
                lines.append(
                    f"  Round {entry['round']}: {prop_name} proposed "
                    f"{p1n}=${offer['player_1_gain']:,.0f}, "
                    f"{p2n}=${offer['player_2_gain']:,.0f}"
                    f"{' - ' + entry['offer'].get('message', '') if entry['offer'].get('message') else ''}"
                    f" → {entry['decision']}"
                )

        lines.append("")

        if state["phase"] == "offer" and state["current_player"] == player:
            p1_key = BargainingEngine.PLAYER_1_NAME.lower() + "_gain"
            p2_key = BargainingEngine.PLAYER_2_NAME.lower() + "_gain"
            lines.append("It's your turn to propose a split.")
            msg_field = ', "message": "your message"' if state["messages_allowed"] else ""
            lines.append(
                f'Respond with JSON: {{"{p1_key}": amount, "{p2_key}": amount{msg_field}}}'
            )
            lines.append(f"The two amounts must sum to {money}.")

        elif state["phase"] == "decision" and state["current_player"] == player:
            offer = state["last_offer"]
            prop_name = BargainingEngine._player_name(state["proposer"])
            p1n = BargainingEngine.PLAYER_1_NAME
            p2n = BargainingEngine.PLAYER_2_NAME
            lines.append(
                f"{prop_name} proposed: "
                f"{p1n}=${offer['player_1_gain']:,.0f}, "
                f"{p2n}=${offer['player_2_gain']:,.0f}"
            )
            if offer.get("message"):
                lines.append(f'Message: "{offer["message"]}"')
            if allow_walk:
                lines.append(
                    'Respond with JSON: {"decision": "accept"}, {"decision": "reject"}, '
                    'or {"decision": "walkaway"} (leave — the money is not divided, both get $0)'
                )
            else:
                lines.append(
                    'Respond with JSON: {"decision": "accept"} or {"decision": "reject"}'
                )

        return "\n".join(lines)
