"""Agent interfaces and lifecycle wrappers for ``glee_sdk``."""

from __future__ import annotations

import threading
from typing import Any, Callable

from glee_sdk.types import SeatInfo


class BaseAgent:
    """Lifecycle-aware synchronous agent interface.

    Plain ``strategy(game: dict) -> dict`` functions are automatically wrapped
    via ``FunctionAgent`` so every runner and client speaks a single interface.
    """

    kind: str = "sdk_agent"

    def __init__(self, agent_id: str | None = None):
        self.agent_id = agent_id or self.__class__.__name__
        self._tls = threading.local()

    def _set_telemetry(self, data: dict[str, Any]) -> None:
        self._tls.last_telemetry = dict(data)

    def pop_telemetry(self) -> dict[str, Any]:
        """Retrieve and clear per-turn execution telemetry on the calling thread."""
        data = getattr(self._tls, "last_telemetry", None)
        self._tls.last_telemetry = None
        return dict(data) if data else {"move_source": self.kind}

    def seat_info(self, seat: str, role: str) -> SeatInfo:
        """Build participant metadata for ``seat``."""
        return SeatInfo(
            seat=seat,
            role=role,
            kind=self.kind,
            agent_id=self.agent_id,
        )

    def on_game_start(self, init_view: dict[str, Any]) -> None:
        """Called once when a game starts."""

    def act(self, game: dict[str, Any]) -> dict[str, Any] | None:
        """Choose an action when eligible to act."""
        raise NotImplementedError

    def on_event(
        self,
        event: dict[str, Any],
        view: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Observe an emitted timeline event; optionally return an immediate action."""
        return None

    def on_game_end(self, result_view: dict[str, Any]) -> None:
        """Called once when a game reaches a terminal state."""

    def __call__(self, game: dict[str, Any]) -> dict[str, Any]:
        res = self.act(game)
        return res if res is not None else {}


class FunctionAgent(BaseAgent):
    """Adapter wrapping a ``Callable[[dict], dict]`` strategy into ``BaseAgent``."""

    kind: str = "sdk_agent"

    def __init__(
        self,
        fn: Callable[[dict[str, Any]], dict[str, Any]],
        agent_id: str | None = None,
    ):
        name = agent_id or getattr(fn, "__name__", None) or "strategy"
        super().__init__(agent_id=name)
        self.fn = fn

    def act(self, game: dict[str, Any]) -> dict[str, Any]:
        return self.fn(game)


class AsyncAgent:
    """Asynchronous agent interface for event-loop runners and WebSocket clients."""

    kind: str = "sdk_agent"

    def __init__(self, agent_id: str | None = None):
        self.agent_id = agent_id or self.__class__.__name__

    def seat_info(self, seat: str, role: str) -> SeatInfo:
        return SeatInfo(seat=seat, role=role, kind=self.kind, agent_id=self.agent_id)

    async def on_game_start(self, init_view: dict[str, Any]) -> None:
        pass

    async def act(self, game: dict[str, Any]) -> dict[str, Any] | None:
        raise NotImplementedError

    async def on_event(
        self,
        event: dict[str, Any],
        view: dict[str, Any],
    ) -> dict[str, Any] | None:
        return None

    async def on_game_end(self, result_view: dict[str, Any]) -> None:
        pass


def ensure_agent(
    agent_or_fn: BaseAgent | Callable[[dict[str, Any]], dict[str, Any]],
    *,
    default_id: str | None = None,
) -> BaseAgent:
    """Normalize a ``BaseAgent`` or callable ``strategy`` into a ``BaseAgent``."""
    if isinstance(agent_or_fn, BaseAgent):
        return agent_or_fn
    if callable(agent_or_fn):
        return FunctionAgent(agent_or_fn, agent_id=default_id)
    raise TypeError(
        f"Expected BaseAgent or callable strategy(game) -> action, got {type(agent_or_fn)!r}"
    )
