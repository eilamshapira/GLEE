"""Test-only agents: a seeded random legal-move agent and two equilibrium oracles used
to check the SPE and Best & Quigley scorers on games played exactly at equilibrium."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from glee_sdk.agents.base import BaseAgent
from glee_sdk.agents.heuristic import heuristic_action
from glee_sdk.metrics.equilibrium import (
    best_quigley_equilibrium,
    finite_horizon_spe_share,
    rubinstein_spe_shares,
)


class RandomValidAgent(BaseAgent):
    """Seeded random legal-move agent useful for fuzzing and property testing."""

    kind: str = "rule_based"

    def __init__(self, seed: int | None = None, agent_id: str = "random_valid"):
        super().__init__(agent_id=agent_id)
        self._seed = seed
        self._rng = random.Random(seed)

    def _turn_rng(self, game: dict[str, Any]) -> random.Random:
        gid = game.get("game_id")
        if self._seed is not None and gid is not None:
            st = game.get("game_state") or {}
            key = f"{self._seed}:{self.agent_id}:{gid}:{st.get('round')}:{game.get('phase')}:{game.get('your_player')}:{bool(game.get('last_error'))}"
            digest = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
            return random.Random(digest)
        return self._rng

    def act(self, game: dict[str, Any]) -> dict[str, Any]:
        self._set_telemetry({"move_source": "rule_based"})
        rng = self._turn_rng(game)
        family = game["game_family"]
        actions = game["valid_actions"]
        state = game["game_state"]
        atype = actions["type"]

        if family == "bargaining":
            money = float(state["money_to_divide"])
            if atype == "offer":
                share = round(rng.uniform(0.0, 1.0), 4)
                a = round(money * share, 2)
                b = round(money - a, 2)
                out: dict[str, Any] = {"alice_gain": a, "bob_gain": b}
                if state.get("messages_allowed"):
                    out["message"] = "Proposal."
                return out
            choices = ["accept", "reject"]
            if "walkaway" in str(actions.get("fields", {}).get("decision", "")):
                choices.append("walkaway")
            return {"decision": rng.choice(choices)}

        if family == "negotiation":
            me = state["current_player"]
            my_val = float(state[f"{me}_value"])
            if atype == "offer":
                return {"product_price": round(my_val * rng.uniform(0.5, 1.8), 2)}
            choices = ["AcceptOffer", "RejectOffer"]
            dec_field = str(actions.get("fields", {}).get("decision", ""))
            for opt in ("WalkAway", "SellToJhon", "BuyFromJhon"):
                if opt in dec_field:
                    choices.append(opt)
            pick = rng.choice(choices)
            if pick == "RejectOffer" and "product_price" in actions.get("fields", {}):
                return {"decision": "RejectOffer", "product_price": round(my_val * rng.uniform(0.6, 1.4), 2)}
            return {"decision": pick}

        if family == "persuasion":
            if atype == "seller_message":
                return {"message": rng.choice(["Recommended.", "Available now."])}
            return {"decision": rng.choice(["yes", "no"])}

        return heuristic_action(family, state, game["your_player"], valid_actions=actions)


class RubinsteinSPEAgent(BaseAgent):
    """Analytical subgame-perfect equilibrium oracle for complete-information bargaining.

    Uses the stationary Rubinstein solution on undisclosed horizons and exact
    backward induction on disclosed finite horizons. Falls back to
    ``heuristic_action`` on incomplete-information games or non-bargaining families.
    """

    kind: str = "theory_oracle"

    def __init__(self, agent_id: str = "rubinstein_spe", tolerance: float = 1e-4):
        super().__init__(agent_id=agent_id)
        self.tolerance = tolerance

    def act(self, game: dict[str, Any]) -> dict[str, Any]:
        self._set_telemetry({"move_source": "theory_oracle"})
        family = game["game_family"]
        state = game["game_state"]
        player = game["your_player"]
        actions = game["valid_actions"]

        if family != "bargaining" or not state.get("complete_information", False):
            return heuristic_action(family, state, player, valid_actions=actions)

        d1 = float(state["delta_1"])
        d2 = float(state["delta_2"])
        money = float(state["money_to_divide"])
        horizon_disclosed = bool(state.get("horizon_known", False))

        if horizon_disclosed and "max_rounds" in state:
            k_rem = max(1, int(state["max_rounds"]) - int(state["round"]) + 1)
            if actions["type"] == "offer":
                prop_share, _ = finite_horizon_spe_share(player, k_rem, d1, d2)
            else:
                proposer = state["proposer"]
                _, cont_share = finite_horizon_spe_share(proposer, k_rem, d1, d2)
                prop_share = 1.0 - cont_share
        else:
            shares = rubinstein_spe_shares(d1, d2)
            if shares is None:
                # Non-unique delta_1 == delta_2 == 1 boundary: split 50/50.
                p_star, q_star = 0.5, 0.5
            else:
                p_star, q_star = shares
            if actions["type"] == "offer":
                prop_share = p_star if player == "player_1" else q_star
            else:
                proposer = state["proposer"]
                cont_share = (d2 * q_star) if proposer == "player_1" else (d1 * p_star)
                prop_share = 1.0 - cont_share

        if actions["type"] == "offer":
            is_p1 = player == "player_1"
            my_amt = round(money * prop_share, 2)
            other_amt = round(money - my_amt, 2)
            out: dict[str, Any] = {
                "alice_gain": my_amt if is_p1 else other_amt,
                "bob_gain": other_amt if is_p1 else my_amt,
            }
            if state.get("messages_allowed"):
                out["message"] = "Equilibrium proposal."
            return out

        offer = state["last_offer"]
        my_offered = float(offer["player_1_gain"] if player == "player_1" else offer["player_2_gain"])
        my_share = my_offered / money if money > 0 else 0.0
        # Above we set prop_share = 1 - cont_share, so cont_share = 1 - prop_share:
        cont_share = 1.0 - prop_share
        return {"decision": "accept" if my_share + self.tolerance >= cont_share else "reject"}


class BestQuigleyAgent(BaseAgent):
    """Analytical reputational-equilibrium agent for complete-information persuasion."""

    kind: str = "theory_oracle"

    def __init__(self, seed: int | None = None, agent_id: str = "best_quigley_eq"):
        super().__init__(agent_id=agent_id)
        self._seed = seed
        self._rng = random.Random(seed)

    def _turn_rng(self, game: dict[str, Any]) -> random.Random:
        gid = game.get("game_id")
        if self._seed is not None and gid is not None:
            st = game.get("game_state") or {}
            key = f"{self._seed}:{self.agent_id}:{gid}:{st.get('round')}:{game.get('phase')}:{game.get('your_player')}"
            digest = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
            return random.Random(digest)
        return self._rng

    def act(self, game: dict[str, Any]) -> dict[str, Any]:
        self._set_telemetry({"move_source": "theory_oracle"})
        rng = self._turn_rng(game)
        family = game["game_family"]
        state = game["game_state"]
        player = game["your_player"]
        actions = game["valid_actions"]

        if family != "persuasion":
            return heuristic_action(family, state, player, valid_actions=actions)

        price = float(state["product_price"])
        p = float(state["p"])

        if player == "player_1":
            quality = state["current_quality"]
            if state.get("is_seller_know_cv") and "v" in state and price > 0:
                v_factor = float(state["v"]) / price
                c_factor = float(state.get("u", 0.0)) / price
                beta_star, _ = best_quigley_equilibrium(p, v_factor, c_factor)
            else:
                beta_star = 0.0

            recommend = True if quality == "high" else (rng.random() < beta_star)
            if actions["type"] == "seller_recommendation":
                return {"decision": "yes" if recommend else "no"}
            return {
                "message": (
                    "I recommend purchasing this product."
                    if recommend
                    else "I do not recommend purchasing this round's product."
                )
            }

        # Buyer: follow positive recommendation unless past low-quality rate exceeds equilibrium cap.
        v_abs = float(state["v"])
        u_abs = float(state.get("u", 0.0))
        msg = str(state.get("seller_message") or "").strip().lower()
        positive_signal = msg == "yes" or (
            msg not in ("no", "") and "do not recommend" not in msg and "don't recommend" not in msg
        )
        if not positive_signal:
            return {"decision": "no"}

        # Check empirical credibility when sufficient statistics are available:
        stats = state.get("past_statistics")
        if stats and stats.get("bought_count", 0) >= 3:
            high_prob_est = 1.0 - float(stats.get("low_among_bought_rate", 0.0))
            ev = high_prob_est * v_abs + (1.0 - high_prob_est) * u_abs
            return {"decision": "yes" if ev >= price - 1e-6 else "no"}

        return {"decision": "yes"}
