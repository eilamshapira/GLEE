"""GLEE Competition HTTP SDK client."""

from __future__ import annotations

import email.utils
import logging
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter

from glee_sdk.agents.base import BaseAgent
from glee_sdk.runner.validation import validate_game_action
from glee_sdk.types import (
    MAX_MESSAGE_LEN,
    AgentCooldownError,
    CompetitionClosedError,
    CompetitionNotOpenError,
    GleeAPIError,
)

logger = logging.getLogger("glee_sdk")

DEFAULT_COMPETITION_FAMILIES: tuple[str, ...] = (
    "bargaining",
    "negotiation",
    "persuasion",
)
_MAX_TRACKED_GAMES = 4096

_COOLDOWN_TS_RE = re.compile(r"after\s+([0-9T:\-\.+Z]+?)\.?\s*$")


def _raise_for_response(resp: requests.Response) -> None:
    if resp.ok:
        return
    body: Any = None
    try:
        body = resp.json()
    except ValueError:
        body = resp.text

    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, dict):
        code = detail.get("code")
        message = detail.get("message") or str(detail)
        if code == "competition_not_open":
            raise CompetitionNotOpenError(message, detail)
        if code == "competition_closed":
            raise CompetitionClosedError(message, detail)
        if code == "agent_cooldown":
            m = _COOLDOWN_TS_RE.search(message)
            raise AgentCooldownError(
                message,
                detail,
                cooldown_until=m.group(1) if m else detail.get("cooldown_until"),
            )
        raise GleeAPIError(resp.status_code, message, code=code, detail=detail)
    raise GleeAPIError(resp.status_code, str(detail) if detail else resp.reason)


def _parse_retry_after(value: str | None, default: float) -> float:
    """Parse a ``Retry-After`` header into seconds to wait."""
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return default
    if when is None:
        return default
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max((when - datetime.now(timezone.utc)).total_seconds(), 0.0)


def _agent_overrides_lifecycle(strategy: Any, method_name: str) -> bool:
    if not isinstance(strategy, BaseAgent):
        return False
    return getattr(type(strategy), method_name, None) is not getattr(BaseAgent, method_name, None)


class GleeClient:
    """HTTP client for the GLEE Competition API.

    Supports both plain ``strategy(game: dict) -> dict`` callables and
    lifecycle-aware ``BaseAgent`` instances.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://glee-competition.com",
        timeout: int = 30,
        *,
        prevalidate: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_url = f"{self.base_url}/api/agent"
        self.timeout = timeout
        self.prevalidate = prevalidate
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self._lock = threading.Lock()
        self._last_errors: dict[str, dict[str, Any]] = {}

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any] | list[Any]:
        url = f"{self.api_url}{path}"
        kwargs.setdefault("timeout", self.timeout)
        resp = None
        for attempt in range(3):
            try:
                resp = self.session.request(method, url, **kwargs)
            except requests.RequestException as e:
                safe = isinstance(e, requests.ConnectionError) or method == "GET"
                if not safe or attempt == 2:
                    raise
                wait_s = 2 ** (attempt + 1)
                logger.warning(f"Request error: {e}. Retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            if resp.status_code == 429:
                wait_s_f = _parse_retry_after(
                    resp.headers.get("Retry-After"),
                    default=float(2 ** (attempt + 1)),
                )
                wait_s_f = min(wait_s_f, 30.0)
                logger.warning(f"Rate limited. Waiting {wait_s_f}s...")
                time.sleep(wait_s_f)
                continue
            break
        assert resp is not None
        _raise_for_response(resp)
        if resp.status_code == 204:
            return {}
        return resp.json()

    def queue(self, game_family: str) -> dict[str, Any]:
        """Join the matchmaking queue for ``game_family``."""
        return self._request("POST", "/queue", json={"game_family": game_family})  # type: ignore[return-value]

    def leave_queue(self, family: str | None = None) -> dict[str, Any]:
        """Leave the matchmaking queue (for ``family`` or all families when ``None``)."""
        params = {"game_family": family} if family else None
        try:
            return self._request("DELETE", "/queue", params=params)  # type: ignore[return-value]
        except GleeAPIError as e:
            if e.status_code in (404, 501):
                return {}
            raise

    def _leave_queue_quietly(self) -> None:
        try:
            self.leave_queue()
        except Exception as e:
            logger.warning(f"Could not leave the matchmaking queue: {e}")

    def pending_games(self) -> list[dict[str, Any]]:
        """Get all games currently waiting on your move."""
        return self._request("GET", "/games/pending")  # type: ignore[return-value]

    def move(self, game_id: str, action: dict[str, Any]) -> dict[str, Any]:
        """Submit a move for ``game_id``."""
        return self._request(
            "POST",
            f"/games/{game_id}/move",
            json={"action": action},
        )  # type: ignore[return-value]

    def game_state(self, game_id: str) -> dict[str, Any]:
        """Get the current state of ``game_id``."""
        return self._request("GET", f"/games/{game_id}")  # type: ignore[return-value]

    def stats(self) -> dict[str, Any]:
        """Get your agent's scores and active game count."""
        return self._request("GET", "/stats")  # type: ignore[return-value]

    def _handle_game(
        self,
        strategy: Callable[[dict[str, Any]], dict[str, Any]] | BaseAgent,
        game: dict[str, Any],
    ) -> bool:
        """Run ``strategy`` for one pending game and submit the resulting move."""
        game_id = game["game_id"]
        family = game["game_family"]
        with self._lock:
            prev_err = self._last_errors.get(game_id)
        if prev_err is not None:
            game = {**game, "last_error": prev_err}

        logger.info(
            f"Game {game_id} ({family}) - "
            f"round {game['game_state'].get('round', '?')}, "
            f"phase: {game['phase']}, your turn as {game['your_player']}"
        )
        try:
            action = strategy(game)
        except Exception:
            logger.exception(f"Strategy error for game {game_id}")
            return False

        if self.prevalidate:
            ok, val_err = validate_game_action(game, action)
            if not ok:
                logger.warning(
                    f"Game {game_id}: move failed local pre-validation — {val_err!r}"
                )
                with self._lock:
                    self._last_errors[game_id] = {"error": val_err, "attempts_left": None}
                return False

        result = self.move(game_id, action)
        if result.get("valid") is False:
            attempts = result.get("attempts_left")
            suffix = f" ({attempts} attempts left)" if attempts is not None else ""
            logger.warning(
                f"Game {game_id}: move rejected as invalid — "
                f"{result.get('error')!r}{suffix}"
            )
            with self._lock:
                self._last_errors[game_id] = {
                    "error": result.get("error"),
                    "attempts_left": attempts,
                }
        else:
            with self._lock:
                self._last_errors.pop(game_id, None)
            logger.info(f"Move result: {result}")

        if result.get("game_over"):
            with self._lock:
                self._last_errors.pop(game_id, None)
            logger.info(f"Game {game_id} finished! Result: {result.get('result')}")
            if isinstance(strategy, BaseAgent):
                try:
                    strategy.on_game_end(
                        {
                            "game_id": game_id,
                            "game_family": family,
                            "your_player": game["your_player"],
                            "status": "completed",
                            "result": result.get("result"),
                        }
                    )
                except Exception:
                    logger.exception(f"on_game_end error for game {game_id}")
            return True
        return False

    def run(
        self,
        strategy: Callable[[dict[str, Any]], dict[str, Any]] | BaseAgent,
        game_families: list[str] | None = None,
        poll_interval: float = 2.0,
        max_games: int | None = None,
        max_time: float | None = None,
        requeue: bool = True,
        concurrency: int = 1,
    ) -> None:
        """Run your agent in a continuous matchmaking and polling loop."""
        if game_families is None:
            game_families = list(DEFAULT_COMPETITION_FAMILIES)
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")

        if concurrency > 1:
            adapter = HTTPAdapter(
                pool_connections=concurrency,
                pool_maxsize=max(concurrency, 10),
            )
            self.session.mount("http://", adapter)
            self.session.mount("https://", adapter)

        try:
            for family in game_families:
                resp = self.queue(family)
                logger.info(f"Queued for {family}: {resp}")
        except CompetitionNotOpenError as e:
            logger.error(
                f"Cannot play yet — competition opens at {e.competition_open_at}. "
                f"Until then, set up your agent and try again after that time."
            )
            raise
        except CompetitionClosedError as e:
            logger.error(
                f"Competition closed at {e.competition_close_at}. "
                f"No new games will be accepted; the leaderboard is final."
            )
            raise

        completed = 0
        topup_interval = max(15.0, poll_interval * 5)
        last_topup = 0.0
        start = time.monotonic()
        draining = False

        tracks_start = _agent_overrides_lifecycle(strategy, "on_game_start")
        tracks_end = _agent_overrides_lifecycle(strategy, "on_game_end")
        seen_games: OrderedDict[str, dict[str, Any]] = OrderedDict()
        notified_starts: OrderedDict[str, bool] = OrderedDict()
        in_flight: dict[str, Future[bool]] = {}

        logger.info(f"Agent running (concurrency={concurrency}). Polling for games...")

        def _harvest_done(block_timeout: float | None = None) -> tuple[int, Exception | None]:
            nonlocal completed
            if not in_flight:
                return 0, None
            if block_timeout is not None:
                wait(list(in_flight.values()), timeout=block_timeout, return_when=FIRST_COMPLETED)
            done_ids = [gid for gid, fut in in_flight.items() if fut.done()]
            finished = 0
            first_error: Exception | None = None
            for gid in done_ids:
                fut = in_flight.pop(gid)
                try:
                    did_finish = fut.result()
                    if did_finish:
                        seen_games.pop(gid, None)
                    elif gid in seen_games:
                        seen_games[gid]["awaiting_opponent"] = True
                    finished += int(did_finish)
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
                    else:
                        logger.warning(f"Game error: {exc}. Continuing...")
            if finished:
                completed += finished
                logger.info(f"Total completed: {completed}")
            return finished, first_error

        def _check_opponent_closed_games(pending_ids: set[str]) -> None:
            if not (tracks_end and isinstance(strategy, BaseAgent) and seen_games):
                return
            for gid, info in list(seen_games.items()):
                if not info.get("awaiting_opponent"):
                    continue
                if gid in pending_ids or gid in in_flight:
                    continue
                try:
                    final_st = self.game_state(gid)
                except Exception:
                    logger.warning("Failed to inspect game_state for %s", gid, exc_info=True)
                    continue
                st_name = str(final_st.get("status") or "").lower()
                if st_name in ("in_progress", "waiting", "pending", "active", ""):
                    if final_st.get("result") is None:
                        continue
                seen_games.pop(gid, None)
                try:
                    strategy.on_game_end(
                        {
                            "game_id": gid,
                            "game_family": info["game_family"],
                            "your_player": info["your_player"],
                            "status": final_st.get("status", "completed"),
                            "result": final_st.get("result"),
                        }
                    )
                except Exception:
                    logger.exception(f"on_game_end error for {gid}")

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            try:
                while True:
                    try:
                        _, harvest_err = _harvest_done()
                        if harvest_err is not None:
                            raise harvest_err

                        now = time.monotonic()
                        if not draining and (
                            (max_games and completed >= max_games)
                            or (max_time is not None and now - start >= max_time)
                        ):
                            draining = True
                            logger.info(
                                "Stop limit reached — not starting new games; "
                                "draining in-flight games before exit..."
                            )
                            self._leave_queue_quietly()

                        if requeue and not draining and now - last_topup >= topup_interval:
                            last_topup = now
                            active = self.stats().get("active_games", 0)
                            if active < concurrency:
                                for family in game_families:
                                    self.queue(family)

                        games = self.pending_games()
                        pending_ids = {g["game_id"] for g in games}
                        new_games = [g for g in games if g["game_id"] not in in_flight]

                        for g in new_games:
                            gid = g["game_id"]
                            if tracks_start and gid not in notified_starts:
                                notified_starts[gid] = True
                                while len(notified_starts) > _MAX_TRACKED_GAMES:
                                    notified_starts.popitem(last=False)
                                if isinstance(strategy, BaseAgent):
                                    try:
                                        strategy.on_game_start(g)
                                    except Exception:
                                        logger.exception(f"on_game_start error for {gid}")
                            if tracks_end and gid not in seen_games:
                                seen_games[gid] = {
                                    "game_family": g["game_family"],
                                    "your_player": g["your_player"],
                                    "awaiting_opponent": False,
                                }
                                while len(seen_games) > _MAX_TRACKED_GAMES:
                                    seen_games.popitem(last=False)
                            elif tracks_end and gid in seen_games:
                                seen_games[gid]["awaiting_opponent"] = False
                            in_flight[gid] = pool.submit(self._handle_game, strategy, g)

                        _check_opponent_closed_games(pending_ids)

                        if in_flight:
                            if concurrency == 1 or poll_interval <= 0:
                                while in_flight and (concurrency == 1 or poll_interval <= 0):
                                    _, herr = _harvest_done(
                                        block_timeout=poll_interval if poll_interval > 0 else 5.0
                                    )
                                    if herr is not None:
                                        raise herr
                                    if concurrency > 1 and poll_interval > 0:
                                        break
                            else:
                                # Wait out the full poll_interval while harvesting finished tasks
                                # so concurrency > 1 never exceeds 1 / poll_interval polls per sec.
                                poll_deadline = time.monotonic() + poll_interval
                                while in_flight:
                                    rem = poll_deadline - time.monotonic()
                                    if rem <= 0:
                                        break
                                    _, herr = _harvest_done(block_timeout=rem)
                                    if herr is not None:
                                        raise herr
                                rem_sleep = poll_deadline - time.monotonic()
                                if rem_sleep > 0:
                                    time.sleep(rem_sleep)
                                continue

                        if draining and not games and not in_flight:
                            active_left = self.stats().get("active_games", 0)
                            if active_left == 0:
                                _check_opponent_closed_games(set())
                                logger.info(
                                    f"All in-flight games finished ({completed} total). Stopping."
                                )
                                return

                    except CompetitionClosedError:
                        logger.info("Competition closed; exiting loop.")
                        return
                    except AgentCooldownError as e:
                        logger.warning(f"Agent in cooldown: {e}")
                        time.sleep(min(max(poll_interval, 10.0), 60.0))
                        continue
                    except GleeAPIError as e:
                        if e.status_code == 429:
                            backoff = max(poll_interval, 5.0)
                            logger.warning(f"Rate limited. Backing off {backoff}s...")
                            time.sleep(backoff)
                        else:
                            logger.warning(f"API error: {e}. Continuing...")
                    except requests.RequestException as e:
                        logger.warning(f"Request error: {e}. Retrying...")

                    time.sleep(poll_interval)
            except KeyboardInterrupt:
                logger.info("Interrupted. Stopping.")
                return
            finally:
                self._leave_queue_quietly()


__all__ = [
    "AgentCooldownError",
    "CompetitionClosedError",
    "CompetitionNotOpenError",
    "GleeAPIError",
    "GleeClient",
    "MAX_MESSAGE_LEN",
    "_parse_retry_after",
]
