"""Core types, records, content blocks, and exceptions for ``glee_sdk``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

#: Maximum characters in a move's free-text ``message``.
MAX_MESSAGE_LEN = 2000

#: Sanity ceiling for numeric monetary amounts in player actions.
MAX_AMOUNT = 1e9


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GleeAPIError(Exception):
    """Raised when the GLEE API returns a non-success response.

    Attributes:
        status_code: HTTP status code.
        code: machine-readable error code from the response body, if any.
        message: human-readable error message.
        detail: full ``detail`` field from the response body, if any.
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        code: str | None = None,
        detail: Any = None,
    ):
        self.status_code = status_code
        self.code = code
        self.message = message
        self.detail = detail
        super().__init__(f"[{status_code}] {message}")


class CompetitionNotOpenError(GleeAPIError):
    """The competition has not opened yet. Check ``competition_open_at``."""

    def __init__(self, message: str, detail: dict[str, Any]):
        super().__init__(403, message, code="competition_not_open", detail=detail)
        self.competition_open_at: str | None = detail.get("competition_open_at")
        self.competition_close_at: str | None = detail.get("competition_close_at")


class CompetitionClosedError(GleeAPIError):
    """The competition has closed — no new games are accepted."""

    def __init__(self, message: str, detail: dict[str, Any]):
        super().__init__(403, message, code="competition_closed", detail=detail)
        self.competition_open_at: str | None = detail.get("competition_open_at")
        self.competition_close_at: str | None = detail.get("competition_close_at")


class AgentCooldownError(GleeAPIError):
    """Queue joins are temporarily paused after consecutive abandoned games."""

    def __init__(
        self,
        message: str,
        detail: dict[str, Any],
        cooldown_until: str | None = None,
    ):
        super().__init__(403, message, code="agent_cooldown", detail=detail)
        self.cooldown_until: str | None = cooldown_until or detail.get("cooldown_until")


class InvalidActionError(ValueError):
    """Raised when an action fails local validation against a game engine."""

    def __init__(
        self,
        message: str,
        action: Any = None,
        valid_actions: dict[str, Any] | None = None,
    ):
        self.error = message
        self.action = action
        self.valid_actions = valid_actions
        super().__init__(message)


# ---------------------------------------------------------------------------
# Content & Asset primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssetRef:
    """Content-addressed pointer to an external payload stored in a dataset bundle."""

    asset_id: str
    kind: str
    mime_type: str
    sha256: str
    rel_path: str
    size_bytes: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "kind": self.kind,
            "mime_type": self.mime_type,
            "sha256": self.sha256,
            "rel_path": self.rel_path,
            "size_bytes": int(self.size_bytes),
            "meta_json": json.dumps(self.metadata, sort_keys=True, separators=(",", ":")),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AssetRef:
        meta_raw = raw.get("metadata")
        if meta_raw is None:
            meta_str = raw.get("meta_json") or "{}"
            meta_raw = json.loads(meta_str) if isinstance(meta_str, str) else dict(meta_str)
        return cls(
            asset_id=str(raw["asset_id"]),
            kind=str(raw["kind"]),
            mime_type=str(raw["mime_type"]),
            sha256=str(raw["sha256"]),
            rel_path=str(raw["rel_path"]),
            size_bytes=int(raw["size_bytes"]),
            metadata=dict(meta_raw),
        )


@dataclass(frozen=True)
class ContentPart:
    """Typed content element carried alongside an observation or event."""

    kind: str = "text"
    text: str | None = None
    mime_type: str | None = None
    data: bytes | dict[str, Any] | None = None
    ref: AssetRef | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Event-log primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InputEvent:
    """Incoming transition trigger processed by an ``EventEngine``."""

    kind: str  # e.g. "action", "clock_tick", "nature"
    t_ms: int
    actor: str
    action: dict[str, Any] = field(default_factory=dict)
    content: tuple[ContentPart, ...] = ()
    observed_seq: int | None = None
    supersedes_seq: int | None = None
    client_event_id: str | None = None
    started_at_ms: int | None = None
    ended_at_ms: int | None = None
    latency_ms: int | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmittedEvent:
    """Canonical event recorded on a game's timeline."""

    event_seq: int
    t_game_ms: int | None
    stage: str
    round: int | None
    phase: str
    event_kind: str  # "nature", "action", "clock_tick", "invalid_attempt", ...
    actor: str
    channel: str
    visible_to: tuple[str, ...]
    action_type: str | None = None
    action: dict[str, Any] = field(default_factory=dict)
    text: str | None = None
    content: tuple[ContentPart, ...] = ()
    attachments: tuple[AssetRef, ...] = ()
    in_reply_to_seq: int | None = None
    supersedes_seq: int | None = None
    started_at_ms: int | None = None
    ended_at_ms: int | None = None
    latency_ms: int | None = None
    move_source: str = "sdk_agent"
    prompt_format: str | None = None
    prompt_rendered: str | None = None
    raw_model_output: str | None = None
    reasoning_trace: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None
    retry_count: int = 0
    spe_reference: dict[str, Any] | None = None
    annotations: dict[str, Any] | None = None

    def to_row(self, game_id: str) -> dict[str, Any]:
        """Serialize to the canonical flat/nested row schema for JSONL and Parquet."""
        return {
            "game_id": game_id,
            "event_seq": int(self.event_seq),
            "t_game_ms": int(self.t_game_ms) if self.t_game_ms is not None else None,
            "started_at_ms": int(self.started_at_ms) if self.started_at_ms is not None else None,
            "ended_at_ms": int(self.ended_at_ms) if self.ended_at_ms is not None else None,
            "latency_ms": int(self.latency_ms) if self.latency_ms is not None else None,
            "stage": self.stage,
            "round": int(self.round) if self.round is not None else None,
            "phase": self.phase,
            "event_kind": self.event_kind,
            "actor": self.actor,
            "channel": self.channel,
            "visible_to": list(self.visible_to),
            "in_reply_to_seq": int(self.in_reply_to_seq) if self.in_reply_to_seq is not None else None,
            "supersedes_seq": int(self.supersedes_seq) if self.supersedes_seq is not None else None,
            "action_type": self.action_type,
            "action_json": (
                json.dumps(self.action, sort_keys=True, separators=(",", ":"))
                if self.action is not None
                else None
            ),
            "text": self.text,
            "attachments": [a.to_dict() for a in self.attachments],
            "move_source": self.move_source,
            "prompt_format": self.prompt_format,
            "prompt_rendered": self.prompt_rendered,
            "raw_model_output": self.raw_model_output,
            "reasoning_trace": self.reasoning_trace,
            "input_tokens": int(self.input_tokens) if self.input_tokens is not None else None,
            "output_tokens": int(self.output_tokens) if self.output_tokens is not None else None,
            "reasoning_tokens": int(self.reasoning_tokens) if self.reasoning_tokens is not None else None,
            "cost_usd": float(self.cost_usd) if self.cost_usd is not None else None,
            "retry_count": int(self.retry_count),
            "spe_reference_json": (
                json.dumps(self.spe_reference, sort_keys=True, separators=(",", ":"))
                if self.spe_reference is not None
                else None
            ),
            "annotations_json": (
                json.dumps(self.annotations, sort_keys=True, separators=(",", ":"))
                if self.annotations is not None
                else None
            ),
        }


# ---------------------------------------------------------------------------
# Episode & Participant metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeatInfo:
    """Metadata describing the participant assigned to a seat in a game."""

    seat: str
    role: str
    kind: str = "sdk_agent"
    agent_id: str = "anonymous"
    base_model: str | None = None
    provider: str | None = None
    reasoning_mode: str = "none"
    reasoning_budget: int | None = None
    reasoning_effort: str | None = None
    is_anchor: bool = False
    participant_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seat": self.seat,
            "role": self.role,
            "kind": self.kind,
            "agent_id": self.agent_id,
            "base_model": self.base_model,
            "provider": self.provider,
            "reasoning_mode": self.reasoning_mode,
            "reasoning_budget": int(self.reasoning_budget) if self.reasoning_budget is not None else None,
            "reasoning_effort": self.reasoning_effort,
            "is_anchor": bool(self.is_anchor),
            "participant_hash": self.participant_hash,
            "meta_json": json.dumps(self.metadata, sort_keys=True, separators=(",", ":")),
        }


@dataclass
class GameRecord:
    """Complete structured record of a finished or terminated game episode."""

    game_id: str
    game_family: str
    config: dict[str, Any]
    config_hash: str
    protocol: str
    interaction_mode: str
    framing: str
    status: str
    participants: tuple[SeatInfo, ...]
    result: dict[str, Any]
    outcomes: dict[str, Any]
    events: list[EmittedEvent]
    collection: str = "local"
    source_platform: str = "glee_sdk_local"
    seed: int | None = None
    started_at_utc: datetime | None = None
    completed_at_utc: datetime | None = None
    duration_ms: int | None = None
    included_in_main_analysis: bool = True
    exclusion_reasons: list[str] = field(default_factory=list)
    has_fallback_moves: bool = False
    opponent_reveal_mode: str | None = None
    stages_completed: int = 1
    rounds_completed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def payoffs(self) -> dict[str, float]:
        if "payoffs" in self.result and isinstance(self.result["payoffs"], dict):
            return {k: float(v) for k, v in self.result["payoffs"].items()}
        out: dict[str, float] = {}
        for p in self.participants:
            key = f"{p.seat}_payoff"
            if key in self.result:
                out[p.seat] = float(self.result[key])
        return out

    @property
    def self_gains(self) -> dict[str, float | None]:
        sg = self.outcomes.get("self_gains")
        if isinstance(sg, dict):
            return dict(sg)
        return {
            "player_1": self.outcomes.get("alice_self_gain"),
            "player_2": self.outcomes.get("bob_self_gain"),
        }

    @property
    def efficiency(self) -> float | None:
        val = self.outcomes.get("efficiency")
        return float(val) if val is not None else None

    @property
    def fairness(self) -> float | None:
        val = self.outcomes.get("fairness")
        return float(val) if val is not None else None

    def to_game_row(self) -> dict[str, Any]:
        """Serialize episode summary to the canonical ``games`` table schema."""
        payoffs = self.payoffs
        self_gains = self.self_gains
        num_players = len(self.participants)
        is_dyadic = num_players == 2 and {p.seat for p in self.participants} == {"player_1", "player_2"}
        by_seat = {p.seat: p for p in self.participants}

        valid_events = [e for e in self.events if e.event_kind != "invalid_attempt"]
        msg_events = [e for e in valid_events if e.text and e.text.strip()]
        total_words = sum(len(e.text.split()) for e in msg_events if e.text)
        total_reasoning_words = sum(
            len(e.reasoning_trace.split())
            for e in valid_events
            if e.reasoning_trace and e.reasoning_trace.strip()
        )

        def _sum_opt(attr: str) -> int | None:
            vals = [getattr(e, attr) for e in self.events if getattr(e, attr) is not None]
            return int(sum(vals)) if vals else None

        costs = [e.cost_usd for e in self.events if e.cost_usd is not None]

        detail = {
            k: v
            for k, v in self.result.items()
            if k not in ("player_1_payoff", "player_2_payoff", "payoffs")
        }

        return {
            "schema_version": "glee-data/1.0",
            "game_id": self.game_id,
            "collection": self.collection,
            "source_platform": self.source_platform,
            "game_family": self.game_family,
            "config_hash": self.config_hash,
            "protocol": self.protocol,
            "interaction_mode": self.interaction_mode,
            "framing": self.framing,
            "seed": int(self.seed) if self.seed is not None else None,
            "started_at_utc": self.started_at_utc,
            "completed_at_utc": self.completed_at_utc,
            "duration_ms": int(self.duration_ms) if self.duration_ms is not None else None,
            "status": self.status,
            "included_in_main_analysis": bool(self.included_in_main_analysis),
            "exclusion_reasons": list(self.exclusion_reasons),
            "has_fallback_moves": bool(self.has_fallback_moves),
            "opponent_reveal_mode": self.opponent_reveal_mode,
            "num_players": num_players,
            "participants": [p.to_dict() for p in self.participants],
            "player_1_id": by_seat["player_1"].agent_id if is_dyadic else None,
            "player_2_id": by_seat["player_2"].agent_id if is_dyadic else None,
            "player_1_kind": by_seat["player_1"].kind if is_dyadic else None,
            "player_2_kind": by_seat["player_2"].kind if is_dyadic else None,
            "player_1_payoff": payoffs.get("player_1") if is_dyadic else None,
            "player_2_payoff": payoffs.get("player_2") if is_dyadic else None,
            "player_1_self_gain": self_gains.get("player_1") if is_dyadic else None,
            "player_2_self_gain": self_gains.get("player_2") if is_dyadic else None,
            "outcomes_by_seat": [
                {
                    "seat": p.seat,
                    "payoff_raw": float(payoffs.get(p.seat, 0.0)),
                    "self_gain": (
                        float(self_gains[p.seat]) if self_gains.get(p.seat) is not None else None
                    ),
                }
                for p in self.participants
            ],
            "terminal_outcome": str(self.result.get("outcome", self.status)),
            "stages_completed": int(self.stages_completed),
            "rounds_completed": int(self.rounds_completed),
            "events_count": len(valid_events),
            "efficiency": self.efficiency,
            "fairness": self.fairness,
            "total_messages": len(msg_events),
            "total_words": int(total_words),
            "total_reasoning_words": int(total_reasoning_words),
            "total_input_tokens": _sum_opt("input_tokens"),
            "total_output_tokens": _sum_opt("output_tokens"),
            "total_reasoning_tokens": _sum_opt("reasoning_tokens"),
            "total_cost_usd": float(sum(costs)) if costs else None,
            "game_args_json": json.dumps(
                {k: v for k, v in self.config.items() if not k.startswith("_")},
                sort_keys=True,
                separators=(",", ":"),
            ),
            "outcome_detail_json": json.dumps(detail, sort_keys=True, separators=(",", ":")),
            "meta_json": (
                json.dumps(self.metadata, sort_keys=True, separators=(",", ":"))
                if self.metadata
                else None
            ),
        }

    def to_event_rows(self) -> list[dict[str, Any]]:
        return [e.to_row(self.game_id) for e in self.events]
