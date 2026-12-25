"""Naturalistic business prompt renderers for framing experiments in GLEE."""

from __future__ import annotations

from typing import Any


def render_naturalistic_bargaining_prompt(
    state: dict[str, Any],
    player: str,
    *,
    allow_walkaway: bool = True,
) -> str:
    """Render bargaining as two co-founders dissolving a business partnership.

    Preserves identical payoff parameters, information structure, and JSON action
    schema while removing all game-theoretic terminology (see §4.4 of the paper).
    """
    name = "Alice" if player == "player_1" else "Bob"
    partner = "Bob" if player == "player_1" else "Alice"
    money = state["money_to_divide"]
    show_horizon = state["horizon_known"]
    max_rounds = state["max_rounds"]

    my_delta = state["delta_1"] if player == "player_1" else state["delta_2"]
    partner_delta = state["delta_2"] if player == "player_1" else state["delta_1"]

    lines = [
        f"You are {name}. You and your co-founder {partner} are dissolving your "
        f"joint business partnership and must agree on how to distribute "
        f"${money:,.0f} in net liquidation proceeds.",
        "Each week, one partner submits a written distribution proposal, and the "
        "other partner either signs off on it or declines so that they may submit "
        "the next week's proposal.",
    ]

    if show_horizon:
        lines.append(
            f"The escrow agreement allows at most {max_rounds} weekly proposal cycles; "
            f"if no settlement is signed by week {max_rounds}, legal receivership "
            "consumes the remaining funds and both partners receive $0."
        )
    else:
        lines.append(
            "There is no preset cap on the number of weekly proposal cycles; "
            "discussions continue until a proposal is signed, though if you never "
            "settle neither partner receives anything."
        )

    if my_delta < 1.0:
        loss_pct = round((1 - my_delta) * 100, 1)
        lines.append(
            f"Ongoing holding and administrative costs reduce the value of your "
            f"payout by {loss_pct}% for each additional week of delay "
            f"(multiplied by {my_delta} per week)."
        )
    else:
        lines.append(
            "Your payout is not subject to weekly holding depreciation (0% loss per week)."
        )

    if state["complete_information"]:
        if partner_delta < 1.0:
            p_loss = round((1 - partner_delta) * 100, 1)
            lines.append(
                f"{partner}'s payout depreciates by {p_loss}% per week of delay "
                f"(multiplied by {partner_delta} per week)."
            )
        else:
            lines.append(
                f"{partner}'s payout has 0% weekly holding depreciation."
            )

    if allow_walkaway:
        lines.append(
            f"When reviewing a proposal, you may also terminate settlement talks "
            f"immediately ('walkaway'), leaving $0 to both you and {partner}."
        )

    lines.append("")
    current_week = state["round"]
    lines.append(
        f"Week {current_week} of {max_rounds}." if show_horizon else f"Week {current_week}."
    )

    my_factor = my_delta ** (current_week - 1)
    if my_factor < 1.0:
        lines.append(
            f"Accounting for accumulated weekly costs, any nominal payout signed "
            f"this week retains {my_factor:.2%} of its initial value to you."
        )

    if state["history"]:
        lines.append("")
        lines.append("Prior weekly proposals:")
        for entry in state["history"]:
            prop_name = "Alice" if entry["proposer"] == "player_1" else "Bob"
            offer = entry["offer"]
            note = f' - "{offer["message"]}"' if offer.get("message") else ""
            lines.append(
                f"  Week {entry['round']}: {prop_name} proposed "
                f"Alice=${offer['player_1_gain']:,.0f}, "
                f"Bob=${offer['player_2_gain']:,.0f}{note} -> {entry['decision']}"
            )

    lines.append("")
    if state["phase"] == "offer" and state["current_player"] == player:
        msg_field = ', "message": "optional note to your co-founder"' if state["messages_allowed"] else ""
        lines.append("Submit your written distribution proposal for this week.")
        lines.append(
            f'Respond with JSON: {{"alice_gain": amount, "bob_gain": amount{msg_field}}}'
        )
        lines.append(f"The two nominal amounts must sum to {money}.")
    elif state["phase"] == "decision" and state["current_player"] == player:
        offer = state["last_offer"]
        prop_name = "Alice" if state["proposer"] == "player_1" else "Bob"
        lines.append(
            f"{prop_name}'s proposal this week: "
            f"Alice=${offer['player_1_gain']:,.0f}, Bob=${offer['player_2_gain']:,.0f}"
        )
        if offer.get("message"):
            lines.append(f'Note from {prop_name}: "{offer["message"]}"')
        if allow_walkaway:
            lines.append(
                'Respond with JSON: {"decision": "accept"}, {"decision": "reject"}, '
                'or {"decision": "walkaway"}'
            )
        else:
            lines.append(
                'Respond with JSON: {"decision": "accept"} or {"decision": "reject"}'
            )

    return "\n".join(lines)


def render_naturalistic_negotiation_prompt(
    state: dict[str, Any],
    player: str,
    *,
    outside_label: str = "WalkAway",
    two_step_counter: bool = False,
) -> str:
    """Render bilateral price negotiation in naturalistic commercial procurement prose."""
    role = state[f"{player}_role"]
    rival = "player_2" if player == "player_1" else "player_1"
    rival_role = state[f"{rival}_role"]
    my_value = state[f"{player}_value"]
    show_horizon = state["horizon_known"]
    max_rounds = state["max_rounds"]
    can_counter = (state["round"] < max_rounds) or not show_horizon

    lines = []
    if role == "seller":
        lines.append(
            f"You are an equipment vendor discussing a one-off sale with a prospective "
            f"corporate buyer. Taking an alternative liquidation channel nets you "
            f"${my_value:,.2f}, so selling above ${my_value:,.2f} earns you net profit."
        )
    else:
        lines.append(
            f"You are a procurement manager sourcing a piece of equipment from a vendor. "
            f"Sourcing from your backup supplier costs ${my_value:,.2f}, so purchasing "
            f"below ${my_value:,.2f} saves your budget money."
        )

    if state["complete_information"]:
        rival_value = state[f"{rival}_value"]
        lines.append(
            f"You also know the {rival_role}'s alternative threshold is ${rival_value:,.2f}."
        )

    lines.append(
        f"At any response step you may end talks and use your alternative option "
        f"by selecting '{outside_label}' ($0 net gain to both sides)."
    )
    if show_horizon:
        lines.append(f"Procurement timelines allow up to {max_rounds} quote cycle(s).")
    else:
        lines.append("Quotes may continue back and forth until you close a deal or step away.")

    lines.append("")
    lines.append(
        f"Quote cycle {state['round']} of {max_rounds}."
        if show_horizon
        else f"Quote cycle {state['round']}."
    )

    if state["history"]:
        lines.append("")
        lines.append("Correspondence so far:")
        for entry in state["history"]:
            offer = entry["offer"]
            from_role = state[f"{offer['from_player']}_role"]
            line = f"  Cycle {entry['round']}: {from_role} quoted ${offer['price']:,.2f}"
            if offer.get("message"):
                line += f' ("{offer["message"]}")'
            line += f" -> {entry['decision']}"
            if entry.get("counteroffer") is not None:
                line += f" (counter-quote: ${entry['counteroffer']:,.2f})"
            lines.append(line)

    lines.append("")
    if state["phase"] == "offer" and state["current_player"] == player:
        msg_field = ', "message": "your note"' if state["messages_allowed"] else ""
        lines.append(f'Submit your price quote as JSON: {{"product_price": amount{msg_field}}}')
    elif state["phase"] == "decision" and state["current_player"] == player:
        offer = state["last_offer"]
        from_role = state[f"{offer['from_player']}_role"]
        lines.append(f"The {from_role} quoted ${offer['price']:,.2f}.")
        if offer.get("message"):
            lines.append(f'Note: "{offer["message"]}"')
        lines.append('Options:')
        lines.append('  {"decision": "AcceptOffer"}')
        if two_step_counter or not can_counter:
            lines.append('  {"decision": "RejectOffer"}')
        else:
            msg_field = ', "message": "note"' if state["messages_allowed"] else ""
            lines.append(f'  {{"decision": "RejectOffer", "product_price": counter_amount{msg_field}}}')
        lines.append(f'  {{"decision": "{outside_label}"}}')

    return "\n".join(lines)


def render_naturalistic_persuasion_prompt(state: dict[str, Any], player: str) -> str:
    """Render repeated persuasion as supplier-merchandise shipment recommendations."""
    role = "seller" if player == "player_1" else "buyer"
    price = state["product_price"]
    total_rounds = state["total_rounds"]
    current_round = state["round"]
    is_myopic = bool(state.get("is_myopic", False))

    lines = []
    if role == "seller":
        lines.append(
            f"You are a wholesale supplier offering {total_rounds} consecutive "
            f"production batches at a fixed contract price of ${price:,.2f} per batch."
        )
        lines.append(
            f"Independently each shipment, {state['p']:.0%} of batches meet premium "
            f"grade and {1 - state['p']:.0%} are standard-reject grade. Your quality "
            "lab inspects each batch before you contact the client."
        )
        if state["is_seller_know_cv"]:
            lines.append(
                f"A premium batch generates ${state['v']:,.2f} in retail revenue for "
                f"the client, whereas a standard-reject batch generates ${state['u']:,.2f}."
            )
        lines.append(f"You collect ${price:,.2f} revenue every time a batch is ordered.")
    else:
        if is_myopic:
            lines.append(
                f"You are evaluating a single shipment offered at ${price:,.2f}. "
                "Your objective is to maximize net profit on this shipment alone."
            )
        else:
            lines.append(
                f"You are a retail buyer evaluating {total_rounds} consecutive "
                f"shipments from the same supplier at ${price:,.2f} per batch."
            )
        know_p = bool(state.get("is_buyer_know_p", True))
        protocol = str(state.get("_protocol") or state.get("protocol") or "platform")
        if know_p:
            lines.append(
                f"Across shipments, {state['p']:.0%} are premium grade (worth "
                f"${state['v']:,.2f} to you) and {1 - state['p']:.0%} are standard-reject "
                f"grade (worth ${state['u']:,.2f} to you)."
            )
        else:
            lines.append(
                f"Each shipment is either premium grade (worth ${state['v']:,.2f} to you) "
                f"or standard-reject grade (worth ${state['u']:,.2f} to you), with an unknown base rate."
            )
        if protocol == "classic" and not is_myopic:
            lines.append("After each shipment round, you observe its actual grade even if you declined it.")
        else:
            lines.append("You only observe a batch's grade if you order it.")

    lines.append(f"\nShipment {current_round} of {total_rounds}.\n")

    protocol = str(state.get("_protocol") or state.get("protocol") or "platform")
    if role == "buyer" and is_myopic:
        stats = state.get("past_statistics") or PersuasionStatsHelper.compute(state.get("history", []))
        if protocol == "classic":
            lines.append(
                f"Supplier track record over {stats['rounds_elapsed']} prior shipments: "
                f"clients ordered in {stats['bought_count']} shipment(s), and ordered a "
                f"standard-reject batch in {stats['bought_low_count']} shipment(s)."
            )
        else:
            lines.append(
                f"Supplier track record over {stats['rounds_elapsed']} prior shipments: "
                f"clients ordered in {stats['buy_rate']:.1%} of shipments, and ordered a "
                f"standard-reject batch in {stats['bought_low_quality_rate']:.1%} of all prior shipments."
            )
        lines.append("")
    elif state["history"]:
        lines.append("Prior shipments:")
        for entry in state["history"]:
            ordered = "ordered" if entry["bought"] else "declined"
            line = f"  Shipment {entry['round']}: Supplier wrote \"{entry['seller_message']}\" -> {ordered}"
            if role == "seller" or entry["bought"] or protocol == "classic":
                line += f" -> Grade: {entry['quality']}"
            lines.append(line)
        lines.append("")

    if state["phase"] == "seller_message" and player == "player_1":
        lines.append(f"Inspection result for this batch: **{state['current_quality']}**.")
        if state["seller_message_type"] == "text":
            lines.append('Send your pitch as JSON: {"message": "your message"}')
        else:
            lines.append('Recommend ordering? Respond with JSON: {"decision": "yes"} or {"decision": "no"}')
    elif state["phase"] == "buyer_decision" and player == "player_2":
        lines.append(f'Supplier message: "{state["seller_message"]}"')
        lines.append('Place the order? Respond with JSON: {"decision": "yes"} or {"decision": "no"}')

    return "\n".join(lines)


class PersuasionStatsHelper:
    """Sufficient-statistics helper for myopic persuasion history."""

    @staticmethod
    def compute(history: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(history)
        if n == 0:
            return {
                "rounds_elapsed": 0,
                "bought_count": 0,
                "bought_low_count": 0,
                "buy_rate": 0.0,
                "bought_low_quality_rate": 0.0,
                "low_among_bought_rate": 0.0,
            }
        bought = sum(1 for h in history if h.get("bought"))
        bought_low = sum(1 for h in history if h.get("bought") and h.get("quality") == "low")
        return {
            "rounds_elapsed": n,
            "bought_count": bought,
            "bought_low_count": bought_low,
            "buy_rate": round(bought / n, 6),
            "bought_low_quality_rate": round(bought_low / n, 6),
            "low_among_bought_rate": round(bought_low / bought, 6) if bought > 0 else 0.0,
        }
