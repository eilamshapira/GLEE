"""Simple example agent that plays all three GLEE game families locally or live.

Usage (local offline testing — no server or API key needed):
    python simple_agent.py --local

Usage (live competition server):
    export GLEE_API_KEY=glee_...
    python simple_agent.py
"""

from __future__ import annotations

import argparse
import logging
import os

from glee_sdk import GleeClient, LocalClient, summarize_outcomes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def strategy(game: dict) -> dict:
    """A simple strategy that handles all three game families."""
    family = game["game_family"]
    actions = game["valid_actions"]
    state = game["game_state"]

    if family == "bargaining":
        return bargaining_strategy(actions, state)
    if family == "negotiation":
        return negotiation_strategy(actions, state)
    if family == "persuasion":
        return persuasion_strategy(actions, state)
    raise ValueError(f"Unknown game family: {family}")


def bargaining_strategy(actions: dict, state: dict) -> dict:
    """50/50 split proposer; accept if getting >= 40%."""
    money = state["money_to_divide"]

    if actions["type"] == "offer":
        half = money / 2
        return {"alice_gain": half, "bob_gain": half, "message": "Fair split?"}

    if actions["type"] == "decision":
        offer = state["last_offer"]
        my_gain = offer[f"{state['current_player']}_gain"]
        return {"decision": "accept" if my_gain >= money * 0.4 else "reject"}

    return {}


def negotiation_strategy(actions: dict, state: dict) -> dict:
    """Offer markup/discount; accept any profitable trade."""
    me = state["current_player"]
    role = state[f"{me}_role"]
    my_value = state[f"{me}_value"]

    if actions["type"] == "offer":
        mult = 1.5 if role == "seller" else 0.7
        return {"product_price": round(my_value * mult, 2), "message": "Fair offer"}

    if actions["type"] == "decision":
        offer_price = state["last_offer"]["price"]
        profitable = (offer_price <= my_value) if role == "buyer" else (offer_price >= my_value)
        if profitable:
            return {"decision": "AcceptOffer"}
        counter = round(my_value * (0.8 if role == "buyer" else 1.3), 2)
        if "product_price" in actions.get("fields", {}):
            return {"decision": "RejectOffer", "product_price": counter}
        return {"decision": "RejectOffer"}

    return {}


def persuasion_strategy(actions: dict, state: dict) -> dict:
    """Seller: always recommend. Buyer: buy if expected value exceeds price."""
    if actions["type"] == "seller_message":
        return {"message": "This is a great product, I highly recommend it!"}
    if actions["type"] == "seller_recommendation":
        return {"decision": "yes"}
    if actions["type"] == "buyer_decision":
        expected_value = state["p"] * state["v"] + (1 - state["p"]) * state["u"]
        return {"decision": "yes" if expected_value > state["product_price"] else "no"}
    return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="Play offline against HeuristicAgent.")
    parser.add_argument("--games", type=int, default=12, help="Number of local games.")
    args = parser.parse_args()

    if args.local:
        local = LocalClient(seed=42)
        records = local.run(strategy, max_games=args.games)
        print("Local run summary:", summarize_outcomes(records))
    else:
        api_key = os.environ.get("GLEE_API_KEY", "")
        if not api_key:
            print("Set GLEE_API_KEY environment variable (or pass --local to test offline)")
            raise SystemExit(1)
        base_url = os.environ.get("GLEE_API_URL")
        client = GleeClient(api_key=api_key, base_url=base_url) if base_url else GleeClient(api_key=api_key)
        print(f"Agent stats: {client.stats()}")
        client.run(strategy)
