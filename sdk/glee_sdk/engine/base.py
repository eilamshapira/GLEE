"""Base event-driven, turn-based, and simultaneous-stage game engine abstractions."""

from __future__ import annotations

import copy
import math
import random
from abc import ABC, abstractmethod
from typing import Any

from glee_sdk.types import MAX_AMOUNT, MAX_MESSAGE_LEN, ContentPart, EmittedEvent, InputEvent

#: Horizon values at or below this cap are disclosed to players; larger caps encode T=infinity.
HORIZON_DISCLOSURE_MAX = 20

#: Memoryless termination parameters for undisclosed horizons under ``platform``.
RANDOM_STOP_FROM = 95
RANDOM_STOP_PROB = 1 / 3


def horizon_known(max_rounds: int | float) -> bool:
    """Return True when ``max_rounds`` represents a finite, disclosed deadline."""
    return 0 < int(max_rounds) <= HORIZON_DISCLOSURE_MAX


def draw_hidden_horizon(rng: Any = random) -> int:
    """Draw the realized final round of an undisclosed-horizon game.

    From ``RANDOM_STOP_FROM`` onward, each rejected round ends the game with
    probability ``RANDOM_STOP_PROB`` (memoryless geometric tail, mean 97).
    """
    stop = RANDOM_STOP_FROM
    while rng.random() >= RANDOM_STOP_PROB:
        stop += 1
    return stop


def parse_amount(raw: Any) -> float:
    """Parse a user-supplied numeric field into a finite float.

    Strips thousands separators and a leading ``$``, and rejects NaN/Infinity.
    """
    if isinstance(raw, (list, dict, bool)) or raw is None:
        raise TypeError("amount must be numeric")
    val = float(str(raw).replace(",", "").replace("$", ""))
    if not math.isfinite(val):
        raise ValueError("amount must be finite")
    return val


def strip_internal_keys(obj: Any) -> Any:
    """Recursively strip private engine keys starting with ``_`` from a view."""
    if isinstance(obj, dict):
        return {
            k: strip_internal_keys(v)
            for k, v in obj.items()
            if not str(k).startswith("_")
        }
    if isinstance(obj, list):
        return [strip_internal_keys(x) for x in obj]
    return obj


class EventEngine(ABC):
    """General event-driven state machine for GLEE environments.

    All methods are pure functions operating on state dictionaries with no I/O
    or external side effects. Supports arbitrary seat counts, scheduled clock
    wakeups, and selective per-seat event visibility.
    """

    interaction_mode: str = "event_driven"

    @classmethod
    def players(cls, config: dict[str, Any]) -> tuple[str, ...]:
        """Return the ordered seat identifiers participating in ``config``."""
        n = int(config.get("num_players", 2))
        return tuple(f"player_{i + 1}" for i in range(n))

    @classmethod
    def roles(cls, config: dict[str, Any]) -> dict[str, str]:
        """Return the role label for each seat in ``config``."""
        return {seat: seat for seat in cls.players(config)}

    @classmethod
    @abstractmethod
    def init_game(
        cls,
        config: dict[str, Any],
        *,
        rng: Any = random,
        protocol: str = "platform",
        framing: str = "canonical",
    ) -> tuple[dict[str, Any], list[EmittedEvent]]:
        """Initialize game state and return ``(initial_state, initial_events)``."""

    @classmethod
    @abstractmethod
    def eligible_actors(cls, state: dict[str, Any], t_ms: int = 0) -> set[str]:
        """Return the set of seats eligible to submit an action at ``t_ms``."""

    @classmethod
    def next_wakeup_ms(cls, state: dict[str, Any]) -> int | None:
        """Return the next autonomous clock timestamp, or ``None`` if purely actor-driven."""
        return None

    @classmethod
    @abstractmethod
    def get_player_view(cls, state: dict[str, Any], player: str) -> dict[str, Any]:
        """Return ``state`` filtered to the information set visible to ``player``."""

    @classmethod
    @abstractmethod
    def get_player_config(cls, config: dict[str, Any], player: str) -> dict[str, Any]:
        """Return ``config`` filtered to parameters visible to ``player``."""

    @classmethod
    @abstractmethod
    def get_valid_actions(cls, state: dict[str, Any], player: str) -> dict[str, Any]:
        """Return the legal action specification for ``player`` in ``state``."""

    @classmethod
    @abstractmethod
    def generate_prompt(cls, state: dict[str, Any], player: str) -> str:
        """Render the textual prompt describing ``state`` from ``player``'s perspective."""

    @classmethod
    def get_observation(
        cls,
        state: dict[str, Any],
        player: str,
        *,
        game_id: str = "local",
        opponent: dict[str, Any] | None = None,
        t_ms: int = 0,
        last_error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the standard observation payload passed to an agent."""
        obs: dict[str, Any] = {
            "game_id": game_id,
            "game_family": state.get("game_family", ""),
            "your_player": player,
            "phase": state.get("phase", ""),
            "opponent": opponent if opponent is not None else {"type": "hidden", "name": None},
            "game_state": cls.get_player_view(state, player),
            "valid_actions": cls.get_valid_actions(state, player),
            "prompt": cls.generate_prompt(state, player),
        }
        if t_ms:
            obs["t_game_ms"] = int(t_ms)
        if last_error is not None:
            obs["last_error"] = last_error
        return obs

    @classmethod
    @abstractmethod
    def step(
        cls,
        state: dict[str, Any],
        event: InputEvent,
    ) -> tuple[bool, str, dict[str, Any], list[EmittedEvent]]:
        """Validate and apply ``event``, returning ``(valid, error, new_state, emitted)``."""

    @classmethod
    @abstractmethod
    def is_game_over(cls, state: dict[str, Any]) -> bool:
        """Return True if ``state`` has reached a terminal outcome."""

    @classmethod
    @abstractmethod
    def get_result(cls, state: dict[str, Any]) -> dict[str, Any]:
        """Return the terminal result summary (only valid once ``is_game_over`` is True)."""

    @classmethod
    def filter_result_for_player(cls, result: dict[str, Any], player: str) -> dict[str, Any]:
        """Return ``result`` stripped of any fields hidden from ``player``."""
        return result

    @classmethod
    def finalize_incomplete(cls, state: dict[str, Any], reason: str) -> dict[str, Any]:
        """Compute terminal payoffs when a game ends abnormally (e.g. timeout)."""
        seats = cls.players(state)
        res: dict[str, Any] = {
            "outcome": reason,
            "payoffs": {s: 0.0 for s in seats},
        }
        if len(seats) == 2 and seats == ("player_1", "player_2"):
            res["player_1_payoff"] = 0
            res["player_2_payoff"] = 0
        return res


class TurnBasedEngine(EventEngine):
    """Base class for sequential turn-based games compatible with static engine APIs."""

    interaction_mode: str = "turn_based"

    @staticmethod
    @abstractmethod
    def create_initial_state(
        config: dict[str, Any],
        rng: Any = random,
    ) -> dict[str, Any]:
        """Create the initial state dict from ``config``."""

    @staticmethod
    @abstractmethod
    def validate_move(
        state: dict[str, Any],
        player: str,
        move: dict[str, Any],
    ) -> tuple[bool, str]:
        """Validate ``move`` for ``player`` in ``state``."""

    @staticmethod
    @abstractmethod
    def apply_move(
        state: dict[str, Any],
        player: str,
        move: dict[str, Any],
        response_time_ms: int | None = None,
    ) -> dict[str, Any]:
        """Apply a valid ``move`` and return a new state dict."""

    @classmethod
    def init_game(
        cls,
        config: dict[str, Any],
        *,
        rng: Any = random,
        protocol: str = "platform",
        framing: str = "canonical",
    ) -> tuple[dict[str, Any], list[EmittedEvent]]:
        cfg = dict(config)
        cfg.setdefault("_protocol", protocol)
        cfg.setdefault("_framing", framing)
        state = cls.create_initial_state(cfg, rng=rng)
        state["_protocol"] = protocol
        state["_framing"] = framing
        state["_next_seq"] = 0
        initial_events = cls._initial_events(state)
        state["_next_seq"] = len(initial_events)
        return state, initial_events

    @classmethod
    def _initial_events(cls, state: dict[str, Any]) -> list[EmittedEvent]:
        return []

    @classmethod
    def _post_move_events(
        cls,
        prev_state: dict[str, Any],
        new_state: dict[str, Any],
        next_seq: int,
        t_ms: int,
    ) -> list[EmittedEvent]:
        return []

    @classmethod
    def eligible_actors(cls, state: dict[str, Any], t_ms: int = 0) -> set[str]:
        if cls.is_game_over(state):
            return set()
        cur = state.get("current_player")
        return {cur} if cur else set()

    @classmethod
    def sanitize_public_action(
        cls,
        state: dict[str, Any],
        actor: str,
        action: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None]:
        """Filter ``action`` to permitted public fields and extract validated message text."""
        valid_spec = cls.get_valid_actions(state, actor)
        action_type = valid_spec.get("type")
        allowed_fields = set((valid_spec.get("fields") or {}).keys())
        clean: dict[str, Any] = {
            k: v for k, v in action.items() if k in allowed_fields
        }
        allow_msg = (
            action_type == "seller_message"
            or ("messages_allowed" in state and bool(state["messages_allowed"]))
            or ("messages_allowed" not in state and "message" in allowed_fields)
        )
        text_msg: str | None = None
        if allow_msg:
            raw_msg = clean.get("message")
            if isinstance(raw_msg, str) and raw_msg.strip():
                text_msg = raw_msg.strip()
                clean["message"] = text_msg
            else:
                clean.pop("message", None)
        else:
            clean.pop("message", None)
        return clean, text_msg

    @classmethod
    def step(
        cls,
        state: dict[str, Any],
        event: InputEvent,
    ) -> tuple[bool, str, dict[str, Any], list[EmittedEvent]]:
        if event.kind != "action":
            return False, f"Unsupported event kind {event.kind!r} for turn-based game", state, []
        if not isinstance(event.action, dict):
            return False, "Action must be a dictionary", state, []

        ok, err = cls.validate_move(state, event.actor, event.action)
        if not ok:
            return False, err, state, []

        seq = int(state.get("_next_seq", 0))
        valid_spec = cls.get_valid_actions(state, event.actor)
        action_type = valid_spec.get("type")
        clean_action, text_msg = cls.sanitize_public_action(state, event.actor, event.action)

        parts = [p for p in event.content if p.kind != "text" or text_msg is not None]
        if text_msg and not any(p.kind == "text" and p.text == text_msg for p in parts):
            parts.insert(0, ContentPart(kind="text", text=text_msg))

        attachments = tuple(p.ref for p in parts if p.ref is not None)
        all_seats = cls.players(state)

        emitted_action = EmittedEvent(
            event_seq=seq,
            t_game_ms=event.t_ms,
            stage=str(state.get("stage", "main")),
            round=state.get("round"),
            phase=str(state.get("phase", "")),
            event_kind="action",
            actor=event.actor,
            channel="public",
            visible_to=all_seats,
            action_type=action_type,
            action=clean_action,
            text=text_msg,
            content=tuple(parts),
            attachments=attachments,
            in_reply_to_seq=event.observed_seq if event.observed_seq is not None else (seq - 1 if seq > 0 else None),
            supersedes_seq=event.supersedes_seq,
            started_at_ms=event.started_at_ms,
            ended_at_ms=event.ended_at_ms if event.ended_at_ms is not None else event.t_ms,
            latency_ms=event.latency_ms,
            move_source=str(event.telemetry.get("move_source", "sdk_agent")),
            prompt_format=event.telemetry.get("prompt_format"),
            prompt_rendered=event.telemetry.get("prompt_rendered"),
            raw_model_output=event.telemetry.get("raw_model_output"),
            reasoning_trace=event.telemetry.get("reasoning_trace"),
            input_tokens=event.telemetry.get("input_tokens"),
            output_tokens=event.telemetry.get("output_tokens"),
            reasoning_tokens=event.telemetry.get("reasoning_tokens"),
            cost_usd=event.telemetry.get("cost_usd"),
            retry_count=int(event.telemetry.get("retry_count", 0)),
        )

        new_state = cls.apply_move(
            state,
            event.actor,
            event.action,
            response_time_ms=event.latency_ms,
        )
        # Preserve internal protocol/framing markers across pure static apply_move calls.
        for internal_key in ("_protocol", "_framing"):
            if internal_key in state and internal_key not in new_state:
                new_state[internal_key] = state[internal_key]

        emitted = [emitted_action]
        post = cls._post_move_events(state, new_state, seq + 1, event.t_ms)
        emitted.extend(post)
        new_state["_next_seq"] = seq + len(emitted)
        return True, "", new_state, emitted


class SimultaneousStageEngine(EventEngine):
    """Base class for games with synchronous round barriers where multiple seats submit independently.

    Submitted actions are buffered privately in ``state['_staged_moves']`` (hidden
    from other seats via ``strip_internal_keys``) until all required seats for the
    stage have acted, at which point ``resolve_stage`` advances the game state.
    """

    interaction_mode: str = "simultaneous"

    @classmethod
    @abstractmethod
    def required_actors(cls, state: dict[str, Any]) -> tuple[str, ...]:
        """Return all seats expected to submit an action in the current stage."""

    @classmethod
    @abstractmethod
    def validate_stage_move(
        cls,
        state: dict[str, Any],
        player: str,
        move: dict[str, Any],
    ) -> tuple[bool, str]:
        """Validate ``player``'s staged move before buffering it."""

    @classmethod
    @abstractmethod
    def resolve_stage(
        cls,
        state: dict[str, Any],
        staged_moves: dict[str, dict[str, Any]],
        t_ms: int,
    ) -> tuple[dict[str, Any], list[EmittedEvent]]:
        """Advance state once every seat in ``required_actors`` has submitted."""

    @classmethod
    def eligible_actors(cls, state: dict[str, Any], t_ms: int = 0) -> set[str]:
        if cls.is_game_over(state):
            return set()
        staged = state.get("_staged_moves", {})
        return {p for p in cls.required_actors(state) if p not in staged}

    @classmethod
    def step(
        cls,
        state: dict[str, Any],
        event: InputEvent,
    ) -> tuple[bool, str, dict[str, Any], list[EmittedEvent]]:
        if cls.is_game_over(state):
            return False, "Game is already over", state, []
        eligible = cls.eligible_actors(state, event.t_ms)
        if event.actor not in eligible:
            return False, "Actor is not eligible to act in this stage", state, []

        ok, err = cls.validate_stage_move(state, event.actor, event.action)
        if not ok:
            return False, err, state, []

        valid_spec = cls.get_valid_actions(state, event.actor)
        allowed_fields = set((valid_spec.get("fields") or {}).keys())
        clean_action = (
            {k: v for k, v in event.action.items() if k in allowed_fields}
            if allowed_fields
            else dict(event.action)
        )
        if "messages_allowed" in state and not state["messages_allowed"]:
            clean_action.pop("message", None)
        msg_txt = (
            clean_action["message"].strip()
            if isinstance(clean_action.get("message"), str) and clean_action["message"].strip()
            else None
        )

        next_state = copy.deepcopy(state)
        staged = dict(next_state.get("_staged_moves", {}))
        staged[event.actor] = clean_action
        next_state["_staged_moves"] = staged

        seq = int(next_state.get("_next_seq", 0))
        # While buffered, only the submitting actor observes their own submission.
        private_sub = EmittedEvent(
            event_seq=seq,
            t_game_ms=event.t_ms,
            stage=str(state.get("stage", "main")),
            round=state.get("round"),
            phase=str(state.get("phase", "simultaneous")),
            event_kind="action",
            actor=event.actor,
            channel=f"staged:{event.actor}",
            visible_to=(event.actor,),
            action_type=valid_spec.get("type"),
            action=dict(clean_action),
            text=msg_txt,
            content=event.content,
            attachments=tuple(p.ref for p in event.content if p.ref is not None),
            latency_ms=event.latency_ms,
            move_source=str(event.telemetry.get("move_source", "sdk_agent")),
        )
        emitted = [private_sub]
        next_state["_next_seq"] = seq + 1

        if len(staged) == len(cls.required_actors(state)):
            next_state.pop("_staged_moves", None)
            resolved_state, resolution_events = cls.resolve_stage(next_state, staged, event.t_ms)
            for idx, rev in enumerate(resolution_events):
                rev.event_seq = seq + 1 + idx
            emitted.extend(resolution_events)
            resolved_state["_next_seq"] = seq + 1 + len(resolution_events)
            return True, "", resolved_state, emitted

        return True, "", next_state, emitted


# Backwards-compatible alias matching backend/app/games/engine/base.py
GameEngine = TurnBasedEngine

__all__ = [
    "EventEngine",
    "GameEngine",
    "HORIZON_DISCLOSURE_MAX",
    "MAX_AMOUNT",
    "MAX_MESSAGE_LEN",
    "RANDOM_STOP_FROM",
    "RANDOM_STOP_PROB",
    "SimultaneousStageEngine",
    "TurnBasedEngine",
    "draw_hidden_horizon",
    "horizon_known",
    "parse_amount",
    "strip_internal_keys",
]
