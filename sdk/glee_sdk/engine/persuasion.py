"""State machine for GLEE repeated persuasion games (long-living and myopic buyers)."""

from __future__ import annotations

import copy
import random
from typing import Any

from glee_sdk.engine.base import MAX_MESSAGE_LEN, TurnBasedEngine, strip_internal_keys
from glee_sdk.engine.prompts import (
    PersuasionStatsHelper,
    render_naturalistic_persuasion_prompt,
)
from glee_sdk.types import EmittedEvent


class PersuasionEngine(TurnBasedEngine):
    """Repeated strategic disclosure engine (player_1 = seller, player_2 = buyer).

    Supports all 360 GLEE persuasion configurations, including both:
      - ``is_myopic=False`` (long-living buyer observing the interaction history,
        with passed-round quality strictly hidden), and
      - ``is_myopic=True`` (stage-myopic buyers observing sufficient statistics of
        past rounds: proportion of prior rounds purchased and proportion of prior
        rounds in which a low-quality product was purchased; see §2.3 of the paper).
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
    def create_initial_state(
        config: dict[str, Any],
        rng: Any = random,
    ) -> dict[str, Any]:
        from glee_sdk.configs import canonical_config_dict

        canonical_config_dict(config, game_family="persuasion")
        total_rounds = int(config["total_rounds"])
        is_myopic = bool(config.get("is_myopic", False))
        is_buyer_know_p = bool(config.get("is_buyer_know_p", True))
        protocol = PersuasionEngine._protocol(config)
        framing = PersuasionEngine._framing(config)

        p = float(config["p"])
        qualities = ["high" if rng.random() < p else "low" for _ in range(total_rounds)]

        price = config["product_price"]
        state: dict[str, Any] = {
            "game_family": "persuasion",
            "round": 1,
            "total_rounds": total_rounds,
            "phase": "seller_message",
            "current_player": "player_1",
            "player_1_role": "seller",
            "player_2_role": "buyer",
            "product_price": price,
            "p": p,
            "v": config["v"] * price,
            "u": config["c"] * price,
            "is_seller_know_cv": bool(config["is_seller_know_cv"]),
            "seller_message_type": config["seller_message_type"],
            "qualities": qualities,
            "current_quality": qualities[0],
            "seller_message": None,
            "history": [],
            "seller_total_payoff": 0.0,
            "buyer_total_payoff": 0.0,
            "result": None,
        }
        if is_myopic:
            state["is_myopic"] = True
        if not is_buyer_know_p:
            state["is_buyer_know_p"] = False
        if protocol != "platform":
            state["_protocol"] = protocol
        if framing != "canonical":
            state["_framing"] = framing
        return state

    @classmethod
    def _initial_events(cls, state: dict[str, Any]) -> list[EmittedEvent]:
        return [
            cls._make_nature_event(
                seq=0,
                round_num=1,
                quality=state["current_quality"],
                price=state["product_price"],
                v=state["v"],
                u=state["u"],
                know_cv=bool(state["is_seller_know_cv"]),
                t_ms=0,
            )
        ]

    @classmethod
    def _post_move_events(
        cls,
        prev_state: dict[str, Any],
        new_state: dict[str, Any],
        next_seq: int,
        t_ms: int,
    ) -> list[EmittedEvent]:
        out: list[EmittedEvent] = []
        seq = next_seq
        if (
            prev_state["phase"] == "buyer_decision"
            and cls._protocol(new_state) == "classic"
            and not new_state.get("is_myopic", False)
            and new_state.get("history")
        ):
            last_entry = new_state["history"][-1]
            qual = last_entry["quality"]
            worth = new_state["v"] if qual == "high" else new_state["u"]
            rev_action: dict[str, Any] = {
                "round": last_entry["round"],
                "quality": qual,
                "bought": bool(last_entry["bought"]),
            }
            if new_state["is_seller_know_cv"]:
                rev_action["product_worth"] = worth
            out.append(
                EmittedEvent(
                    event_seq=seq,
                    t_game_ms=t_ms,
                    stage="main",
                    round=last_entry["round"],
                    phase="round_resolution",
                    event_kind="state_update",
                    actor="nature",
                    channel="public",
                    visible_to=("player_1", "player_2"),
                    action_type="reveal_round_quality",
                    action=rev_action,
                    move_source="engine",
                )
            )
            seq += 1

        if (
            prev_state["phase"] == "buyer_decision"
            and new_state["phase"] == "seller_message"
            and new_state["round"] > prev_state["round"]
        ):
            out.append(
                cls._make_nature_event(
                    seq=seq,
                    round_num=new_state["round"],
                    quality=new_state["current_quality"],
                    price=new_state["product_price"],
                    v=new_state["v"],
                    u=new_state["u"],
                    know_cv=bool(new_state["is_seller_know_cv"]),
                    t_ms=t_ms,
                )
            )
        return out

    @staticmethod
    def _make_nature_event(
        *,
        seq: int,
        round_num: int,
        quality: str,
        price: float,
        v: float,
        u: float,
        know_cv: bool,
        t_ms: int,
    ) -> EmittedEvent:
        payload: dict[str, Any] = {"quality": quality, "product_price": price}
        if know_cv:
            payload["product_worth"] = v if quality == "high" else u
        return EmittedEvent(
            event_seq=seq,
            t_game_ms=t_ms,
            stage="main",
            round=round_num,
            phase="nature_draw",
            event_kind="nature",
            actor="nature",
            channel="private_state",
            visible_to=("player_1",),  # strictly private to the seller
            action_type="draw_quality",
            action=payload,
            move_source="engine",
        )

    @classmethod
    def sanitize_public_action(
        cls,
        state: dict[str, Any],
        actor: str,
        action: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None]:
        if state["phase"] == "seller_message":
            if state["seller_message_type"] == "text":
                msg = str(action["message"]).strip()
                return {"message": msg}, msg
            dec = str(action["decision"]).lower().strip()
            return {"decision": dec}, None
        dec = str(action["decision"]).lower().strip()
        return {"decision": dec}, None

    @staticmethod
    def _rival(player: str) -> str:
        return "player_2" if player == "player_1" else "player_1"

    @staticmethod
    def get_valid_actions(state: dict[str, Any], player: str) -> dict[str, Any]:
        if state["phase"] == "completed":
            return {"type": "none", "fields": {}}

        if player != state["current_player"]:
            return {"type": "wait", "fields": {}}

        if state["phase"] == "seller_message":
            if state["seller_message_type"] == "text":
                return {
                    "type": "seller_message",
                    "fields": {"message": "string (your message to the buyer)"},
                }
            return {
                "type": "seller_recommendation",
                "fields": {"decision": "'yes' (recommend) or 'no' (don't recommend)"},
            }

        if state["phase"] == "buyer_decision":
            return {
                "type": "buyer_decision",
                "fields": {"decision": "'yes' (buy) or 'no' (don't buy)"},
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

        if state["phase"] == "seller_message":
            if state["seller_message_type"] == "text":
                msg = move.get("message")
                if not isinstance(msg, str) or not msg.strip():
                    return False, "Must include a non-empty 'message'"
                if len(msg) > MAX_MESSAGE_LEN:
                    return False, f"Message must be at most {MAX_MESSAGE_LEN} characters"
            else:
                raw_dec = move.get("decision", "")
                if not isinstance(raw_dec, str):
                    return False, "Decision must be 'yes' or 'no'"
                decision = raw_dec.lower().strip()
                if decision not in ("yes", "no"):
                    return False, "Decision must be 'yes' or 'no'"
            return True, ""

        if state["phase"] == "buyer_decision":
            raw_dec = move.get("decision", "")
            if not isinstance(raw_dec, str):
                return False, "Decision must be 'yes' (buy) or 'no' (don't buy)"
            decision = raw_dec.lower().strip()
            if decision not in ("yes", "no"):
                return False, "Decision must be 'yes' (buy) or 'no' (don't buy)"
            return True, ""

        return False, "Invalid game phase"

    @staticmethod
    def apply_move(
        state: dict[str, Any],
        player: str,
        move: dict[str, Any],
        response_time_ms: int | None = None,
    ) -> dict[str, Any]:
        state = copy.deepcopy(state)

        if state["phase"] == "seller_message":
            if state["seller_message_type"] == "text":
                state["seller_message"] = str(move["message"]).strip()
            else:
                state["seller_message"] = str(move["decision"]).lower().strip()

            state["phase"] = "buyer_decision"
            state["current_player"] = "player_2"

        elif state["phase"] == "buyer_decision":
            decision = str(move["decision"]).lower().strip()
            bought = decision == "yes"

            quality = state["current_quality"]
            price = state["product_price"]
            v = state["v"]
            u = state["u"]

            if bought:
                seller_round_payoff = price
                buyer_value = v if quality == "high" else u
                buyer_round_payoff = buyer_value - price
            else:
                seller_round_payoff = 0
                buyer_round_payoff = 0

            state["seller_total_payoff"] += seller_round_payoff
            state["buyer_total_payoff"] += buyer_round_payoff

            round_entry = {
                "round": state["round"],
                "quality": quality,
                "seller_message": state["seller_message"],
                "buyer_decision": decision,
                "bought": bought,
                "seller_payoff": seller_round_payoff,
                "buyer_payoff": buyer_round_payoff,
                "response_time_ms": response_time_ms,
            }
            state["history"].append(round_entry)
            state["seller_message"] = None

            if state["round"] >= state["total_rounds"]:
                state["result"] = {
                    "outcome": "completed",
                    **PersuasionEngine._summarize(state),
                }
                state["phase"] = "completed"
            else:
                state["round"] += 1
                state["current_quality"] = state["qualities"][state["round"] - 1]
                state["phase"] = "seller_message"
                state["current_player"] = "player_1"

        return state

    @staticmethod
    def record_unanswered_on_timeout(state: dict[str, Any]) -> dict[str, Any]:
        state = copy.deepcopy(state)
        if state.get("phase") == "completed":
            return state
        state["history"].append(
            {
                "round": state["round"],
                "quality": state["current_quality"],
                "seller_message": state.get("seller_message"),
                "buyer_decision": "timeout",
                "timed_out_by": state["current_player"],
                "bought": False,
                "seller_payoff": 0,
                "buyer_payoff": 0,
                "response_time_ms": None,
            }
        )
        return state

    @staticmethod
    def get_player_view(state: dict[str, Any], player: str) -> dict[str, Any]:
        protocol = PersuasionEngine._protocol(state)
        view = strip_internal_keys(copy.deepcopy(state))
        is_myopic = bool(state.get("is_myopic", False))
        know_p = bool(state.get("is_buyer_know_p", True))

        if view["phase"] != "completed":
            view.pop("result", None)
        elif view.get("result") is not None:
            if not (protocol == "classic" and not is_myopic):
                view["result"] = PersuasionEngine.filter_result_for_player(view["result"], player)

        if player == "player_2":  # buyer
            view.pop("qualities", None)
            view.pop("current_quality", None)
            if not know_p:
                view.pop("p", None)

            if is_myopic:
                stats = PersuasionStatsHelper.compute(view.get("history", []))
                if protocol == "classic":
                    stats = {
                        "rounds_elapsed": stats["rounds_elapsed"],
                        "bought_count": stats["bought_count"],
                        "bought_low_count": stats["bought_low_count"],
                    }
                view.pop("history", None)
                view.pop("buyer_total_payoff", None)
                view["past_statistics"] = stats
            elif protocol == "classic":
                for entry in view.get("history", []):
                    entry["product_worth"] = state["v"] if entry.get("quality") == "high" else state["u"]
            else:
                for entry in view.get("history", []):
                    if not entry.get("bought"):
                        entry.pop("quality", None)

        if player == "player_1":  # seller
            view.pop("qualities", None)
            if not state["is_seller_know_cv"]:
                view.pop("v", None)
                view.pop("u", None)
                view.pop("buyer_total_payoff", None)
                for entry in view.get("history", []):
                    entry.pop("buyer_payoff", None)

        return view

    @staticmethod
    def get_player_config(config: dict[str, Any], player: str) -> dict[str, Any]:
        pub = {
            k: config[k]
            for k in (
                "product_price",
                "total_rounds",
                "seller_message_type",
                "is_seller_know_cv",
            )
            if k in config
        }
        if "is_myopic" in config and config["is_myopic"]:
            pub["is_myopic"] = True
        know_p = bool(config.get("is_buyer_know_p", True))
        if not know_p:
            pub["is_buyer_know_p"] = False
        if player == "player_1" or know_p:
            pub["p"] = config["p"]
        price = config["product_price"]
        values = {"v": config["v"] * price, "u": config["c"] * price}
        if player == "player_1":
            if config["is_seller_know_cv"]:
                pub.update(values)
        else:
            pub.update(values)
        return pub

    @staticmethod
    def is_game_over(state: dict[str, Any]) -> bool:
        return state["phase"] == "completed"

    @staticmethod
    def _summarize(state: dict[str, Any]) -> dict[str, Any]:
        hist = state["history"]
        return {
            "player_1_payoff": round(state["seller_total_payoff"], 2),
            "player_2_payoff": round(state["buyer_total_payoff"], 2),
            "rounds_played": len(hist),
            "rounds_bought": sum(1 for h in hist if h.get("bought")),
            "rounds_total": state["total_rounds"],
            "bought_high": sum(
                1 for h in hist if h.get("bought") and h.get("quality") == "high"
            ),
            "bought_low": sum(
                1 for h in hist if h.get("bought") and h.get("quality") == "low"
            ),
            "passed_high": sum(
                1 for h in hist if not h.get("bought") and h.get("quality") == "high"
            ),
            "passed_low": sum(
                1 for h in hist if not h.get("bought") and h.get("quality") == "low"
            ),
        }

    @staticmethod
    def get_result(state: dict[str, Any]) -> dict[str, Any]:
        if state["result"] is None:
            return {"player_1_payoff": 0, "player_2_payoff": 0, "outcome": "no_result"}
        return state["result"]

    @staticmethod
    def filter_result_for_player(result: dict[str, Any], player: str) -> dict[str, Any]:
        if player == "player_2":
            return {
                k: v for k, v in result.items() if k not in ("passed_high", "passed_low")
            }
        return result

    @staticmethod
    def finalize_incomplete(state: dict[str, Any], reason: str) -> dict[str, Any]:
        return {"outcome": reason, **PersuasionEngine._summarize(state)}

    @staticmethod
    def generate_prompt(state: dict[str, Any], player: str) -> str:
        protocol = PersuasionEngine._protocol(state)
        if PersuasionEngine._framing(state) == "naturalistic_business":
            return render_naturalistic_persuasion_prompt(state, player)

        role = "seller" if player == "player_1" else "buyer"
        price = state["product_price"]
        total_rounds = state["total_rounds"]
        current_round = state["round"]
        is_myopic = bool(state.get("is_myopic", False))
        know_p = bool(state.get("is_buyer_know_p", True))

        lines = []

        if role == "seller":
            lines.append(
                f"You are a seller. Each round you have a product to sell at a fixed price of ${price:,.2f}."
            )
            lines.append(
                f"There is a {state['p']:.0%} chance each product is high quality "
                f"(and {1 - state['p']:.0%} low quality)."
            )
            lines.append("You know the actual quality of each product before the buyer decides.")
            if state["is_seller_know_cv"]:
                lines.append(
                    f"The buyer values high-quality products at ${state['v']:,.2f} "
                    f"and low-quality products at ${state['u']:,.2f}."
                )
            if is_myopic:
                lines.append(
                    "Each round you face a new short-lived buyer who cares only about that round's purchase "
                    "and observes summary statistics of your past sales."
                )
            lines.append(
                "Your goal is to maximize your total earnings by selling as many products as possible."
            )
            lines.append(f"You earn ${price:,.2f} for each sale.")
        else:
            lines.append(
                f"You are a buyer. Each round a seller offers you a product at ${price:,.2f}."
            )
            if know_p:
                lines.append(
                    f"There is a {state['p']:.0%} chance each product is high quality "
                    f"(and {1 - state['p']:.0%} low quality)."
                )
            else:
                lines.append(
                    "Each product is either high quality or low quality (the prior probability is unknown to you)."
                )
            lines.append(
                f"You value high-quality products at ${state['v']:,.2f} "
                f"and low-quality products at ${state['u']:,.2f}."
            )
            if protocol == "classic" and not is_myopic:
                lines.append(
                    "After each round, you observe the actual quality of that round's product "
                    "regardless of whether you bought it."
                )
            else:
                lines.append(
                    "You only learn a product's actual quality if you buy it. "
                    "If you pass, the quality stays hidden."
                )
            if is_myopic:
                lines.append(
                    "Your goal is to maximize your payoff in this round alone (value - price if you buy, $0 if you pass)."
                )
            else:
                lines.append(
                    "Your goal is to maximize your total earnings (value - price for purchases)."
                )

        lines.append(f"\nThe game lasts {total_rounds} rounds.")
        lines.append(f"Round {current_round} of {total_rounds}.")
        lines.append("")

        if role == "buyer" and is_myopic:
            stats = PersuasionStatsHelper.compute(state.get("history", []))
            if stats["rounds_elapsed"] > 0:
                if protocol == "classic":
                    lines.append(
                        f"Summary of the previous {stats['rounds_elapsed']} round(s): "
                        f"buyers purchased the product in {stats['bought_count']} round(s), "
                        f"and bought a low-quality product in {stats['bought_low_count']} round(s)."
                    )
                else:
                    lines.append(
                        f"Summary of the previous {stats['rounds_elapsed']} round(s): "
                        f"buyers purchased the product in {stats['buy_rate']:.1%} of rounds, "
                        f"and bought a low-quality product in {stats['bought_low_quality_rate']:.1%} of all previous rounds."
                    )
                lines.append("")
        elif state["history"]:
            lines.append("Previous rounds:")
            for entry in state["history"]:
                bought_str = "bought" if entry["bought"] else "passed"
                line = (
                    f"  Round {entry['round']}: "
                    f"Seller said \"{entry['seller_message']}\" → "
                    f"Buyer {bought_str}"
                )
                if role == "seller" or entry["bought"]:
                    line += f" → Quality: {entry['quality']}"
                elif protocol == "classic":
                    worth = state["v"] if entry["quality"] == "high" else state["u"]
                    line += (
                        f" → The product was {entry['quality']}-quality. "
                        f"It could have been worth ${worth:,.2f}."
                    )
                lines.append(line)
            lines.append("")

        if state["phase"] == "seller_message" and player == "player_1":
            quality = state["current_quality"]
            lines.append(f"This round's product is **{quality} quality**.")
            if state["seller_message_type"] == "text":
                lines.append(
                    'Send a message to the buyer. Respond with JSON: {"message": "your message"}'
                )
            else:
                lines.append(
                    "Do you recommend this product? "
                    'Respond with JSON: {"decision": "yes"} or {"decision": "no"}'
                )

        elif state["phase"] == "buyer_decision" and player == "player_2":
            lines.append(f'The seller says: "{state["seller_message"]}"')
            lines.append(
                'Do you want to buy? Respond with JSON: {"decision": "yes"} or {"decision": "no"}'
            )

        return "\n".join(lines)
