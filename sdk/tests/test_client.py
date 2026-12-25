"""Unit tests for the GLEE SDK client.

These mock ``requests.Session.request`` so they run offline and cover the
behaviour that matters: error mapping, retry logic, timeout handling, and the
``run()`` loop's resilience.
"""

import email.utils
import logging
import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
import requests

from glee_sdk import (
    CompetitionClosedError,
    CompetitionNotOpenError,
    GleeAPIError,
    GleeClient,
)
from glee_sdk.client import _parse_retry_after

GAME = {
    "game_id": "g1",
    "game_family": "bargaining",
    "your_player": "player_1",
    "phase": "offer",
    "game_state": {"round": 1},
    "valid_actions": {"type": "offer"},
    "prompt": "Make an offer.",
}


def make_response(status=200, json_body=None, headers=None, text=""):
    """Build a fake ``requests.Response``."""
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status
    resp.ok = 200 <= status < 300
    resp.reason = "reason"
    resp.headers = headers or {}
    resp.text = text
    if json_body is None:
        resp.json.side_effect = ValueError("no json")
    else:
        resp.json.return_value = json_body
    return resp


def make_client(side_effect, **kwargs):
    """Client whose session yields the given responses/exceptions in order."""
    client = GleeClient(api_key="glee_test", base_url="https://example.com", **kwargs)
    client.session.request = MagicMock(side_effect=side_effect)
    return client


# --- error mapping -------------------------------------------------------

def test_competition_not_open_maps_to_typed_error():
    body = {
        "detail": {
            "code": "competition_not_open",
            "message": "not yet",
            "competition_open_at": "2026-10-01T00:00:00Z",
            "competition_close_at": "2026-10-20T00:00:00Z",
        }
    }
    client = make_client([make_response(403, body)])
    with pytest.raises(CompetitionNotOpenError) as exc:
        client.queue("bargaining")
    assert exc.value.competition_open_at == "2026-10-01T00:00:00Z"
    assert exc.value.competition_close_at == "2026-10-20T00:00:00Z"
    assert exc.value.status_code == 403


def test_competition_closed_maps_to_typed_error():
    body = {
        "detail": {
            "code": "competition_closed",
            "message": "done",
            "competition_close_at": "2026-10-20T00:00:00Z",
        }
    }
    client = make_client([make_response(403, body)])
    with pytest.raises(CompetitionClosedError) as exc:
        client.queue("bargaining")
    assert exc.value.competition_close_at == "2026-10-20T00:00:00Z"


def test_generic_error_maps_to_gleeapierror():
    body = {"detail": {"code": "bad_thing", "message": "boom"}}
    client = make_client([make_response(400, body)])
    with pytest.raises(GleeAPIError) as exc:
        client.stats()
    assert exc.value.status_code == 400
    assert exc.value.code == "bad_thing"
    assert "boom" in str(exc.value)


def test_error_with_non_dict_body():
    client = make_client([make_response(500, json_body=None, text="oops")])
    with pytest.raises(GleeAPIError) as exc:
        client.stats()
    assert exc.value.status_code == 500


# --- retry / timeout -----------------------------------------------------

@patch("glee_sdk.client.time.sleep")
def test_retries_on_429_then_succeeds(sleep_mock):
    client = make_client([
        make_response(429, headers={"Retry-After": "0"}),
        make_response(200, {"status": "queued"}),
    ])
    assert client.queue("bargaining") == {"status": "queued"}
    assert client.session.request.call_count == 2


@patch("glee_sdk.client.time.sleep")
def test_429_wait_is_capped(sleep_mock):
    """A huge Retry-After must not block a worker for minutes; the per-attempt
    wait is capped (sustained limiting is absorbed by the caller's loop)."""
    client = make_client([
        make_response(429, headers={"Retry-After": "1000"}),
        make_response(200, {"status": "queued"}),
    ])
    assert client.queue("bargaining") == {"status": "queued"}
    assert sleep_mock.call_args_list[0].args[0] == 30.0  # capped from 1000


def test_retry_after_parsing_variants():
    """Retry-After may be delta-seconds or an HTTP-date (RFC 9110); garbage
    must fall back to the caller's default rather than crash the agent."""
    assert _parse_retry_after("7", default=2.0) == 7.0
    soon = email.utils.format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=10)
    )
    assert 8.0 <= _parse_retry_after(soon, default=2.0) <= 10.0
    past = email.utils.format_datetime(
        datetime.now(timezone.utc) - timedelta(seconds=60)
    )
    assert _parse_retry_after(past, default=2.0) == 0.0  # clamped, not negative
    assert _parse_retry_after("soonish", default=2.0) == 2.0
    assert _parse_retry_after(None, default=2.0) == 2.0


@patch("glee_sdk.client.time.sleep")
def test_429_with_http_date_retry_after(sleep_mock):
    """An HTTP-date Retry-After must be honoured, not raise ValueError (which
    would escape run()'s handlers and kill the agent)."""
    client = make_client([
        make_response(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
        make_response(200, {"status": "queued"}),
    ])
    assert client.queue("bargaining") == {"status": "queued"}
    assert sleep_mock.call_args_list[0].args[0] == 0.0  # past date clamps to 0


@patch("glee_sdk.client.time.sleep")
def test_429_with_garbage_retry_after_falls_back(sleep_mock):
    client = make_client([
        make_response(429, headers={"Retry-After": "soonish"}),
        make_response(200, {"status": "queued"}),
    ])
    assert client.queue("bargaining") == {"status": "queued"}
    assert sleep_mock.call_args_list[0].args[0] == 2.0  # exponential default


@patch("glee_sdk.client.time.sleep")
def test_retries_on_network_error_then_succeeds(sleep_mock):
    client = make_client([
        requests.ConnectionError("down"),
        make_response(200, {"ok": True}),
    ])
    assert client.stats() == {"ok": True}
    assert client.session.request.call_count == 2


@patch("glee_sdk.client.time.sleep")
def test_network_error_exhausts_and_raises(sleep_mock):
    client = make_client([requests.ConnectionError("x")] * 3)
    with pytest.raises(requests.ConnectionError):
        client.stats()
    assert client.session.request.call_count == 3


@patch("glee_sdk.client.time.sleep")
def test_post_not_retried_on_read_timeout(sleep_mock):
    """A timed-out POST is ambiguous — the server may already have processed
    it — so it must NOT be blindly retried (a replayed /move could submit the
    same move twice)."""
    client = make_client([
        requests.ReadTimeout("slow"),
        make_response(200, {"valid": True}),
    ])
    with pytest.raises(requests.ReadTimeout):
        client.move("g1", {"decision": "accept"})
    assert client.session.request.call_count == 1


@patch("glee_sdk.client.time.sleep")
def test_get_retried_on_read_timeout(sleep_mock):
    """GETs are idempotent, so a read timeout is safe to retry."""
    client = make_client([
        requests.ReadTimeout("slow"),
        make_response(200, {"ok": True}),
    ])
    assert client.stats() == {"ok": True}
    assert client.session.request.call_count == 2


@patch("glee_sdk.client.time.sleep")
def test_post_retried_on_connection_error(sleep_mock):
    """A ConnectionError means the request never reached the server, so even a
    POST is safe to retry."""
    client = make_client([
        requests.ConnectionError("refused"),
        make_response(200, {"valid": True}),
    ])
    assert client.move("g1", {"decision": "accept"}) == {"valid": True}
    assert client.session.request.call_count == 2


def test_timeout_is_passed_per_request():
    client = make_client([make_response(200, {})], timeout=12)
    client.stats()
    _, kwargs = client.session.request.call_args
    assert kwargs["timeout"] == 12


def test_204_returns_empty_dict():
    client = make_client([make_response(204)])
    assert client.move("g1", {"decision": "accept"}) == {}


# --- request shaping -----------------------------------------------------

def test_queue_posts_to_correct_url():
    client = make_client([make_response(200, {"status": "queued"})])
    client.queue("negotiation")
    args, kwargs = client.session.request.call_args
    assert args[0] == "POST"
    assert args[1] == "https://example.com/api/agent/queue"
    assert kwargs["json"] == {"game_family": "negotiation"}


def test_move_posts_action_to_game_url():
    client = make_client([make_response(200, {"valid": True})])
    client.move("g42", {"decision": "accept"})
    args, kwargs = client.session.request.call_args
    assert args == ("POST", "https://example.com/api/agent/games/g42/move")
    assert kwargs["json"] == {"action": {"decision": "accept"}}


def test_leave_queue_deletes_with_family_param():
    """The server reads the query param ``game_family`` (not ``family``) —
    sending the wrong name would silently drop the filter and leave ALL queues."""
    client = make_client([make_response(200, {"status": "left"})])
    client.leave_queue("bargaining")
    args, kwargs = client.session.request.call_args
    assert args == ("DELETE", "https://example.com/api/agent/queue")
    assert kwargs["params"] == {"game_family": "bargaining"}


def test_leave_queue_tolerates_missing_endpoint():
    """Older servers without DELETE /queue return 404/501; treated as a no-op."""
    client = make_client([make_response(404, {"detail": {"message": "nope"}})])
    assert client.leave_queue() == {}


# --- invalid-move handling ----------------------------------------------

def test_handle_game_warns_on_invalid_move(caplog):
    """A rejected move is surfaced at WARNING (with the error and remaining
    attempts) and reported as not-finished so the loop retries — never swallowed."""
    client = make_client([
        make_response(200, {"valid": False, "error": "Gains must sum to 100",
                            "attempts_left": 3}),
    ])
    with caplog.at_level(logging.WARNING, logger="glee_sdk"):
        finished = client._handle_game(
            lambda g: {"alice_gain": 1, "bob_gain": 1}, GAME
        )
    assert finished is False
    assert "rejected as invalid" in caplog.text
    assert "3 attempts left" in caplog.text


def test_handle_game_reports_game_over_when_invalid_exhausts_attempts(caplog):
    """When a final invalid move force-closes the game, it's still reported as
    finished (game_over) even though the move was invalid."""
    client = make_client([
        make_response(200, {"valid": False, "error": "bad", "game_over": True,
                            "result": {"outcome": "invalid_moves_exceeded"}}),
    ])
    with caplog.at_level(logging.WARNING, logger="glee_sdk"):
        finished = client._handle_game(lambda g: {"bad": "move"}, GAME)
    assert finished is True
    assert "rejected as invalid" in caplog.text


# --- run() loop resilience ----------------------------------------------

@patch("glee_sdk.client.time.sleep")
def test_run_stops_after_max_games(sleep_mock):
    client = make_client([
        make_response(200, {"status": "queued"}),                       # queue
        make_response(200, [GAME]),                                     # pending
        make_response(200, {"valid": True, "game_over": True, "result": {}}),  # move
        make_response(200, {}),                                         # DELETE queue (drain begins)
        make_response(200, []),                                         # pending (drain) -> empty
        make_response(200, {"active_games": 0}),                        # stats -> idle -> stop
        make_response(200, {}),                                         # DELETE queue (on exit)
    ])
    seen = []

    def strategy(game):
        seen.append(game["game_id"])
        return {"decision": "accept"}

    client.run(strategy, game_families=["bargaining"], requeue=False,
               max_games=1, poll_interval=0)
    assert seen == ["g1"]


@patch("glee_sdk.client.time.sleep")
def test_run_drains_inflight_games_after_max_games(sleep_mock):
    """Hitting max_games stops NEW games but plays already-started ones to the
    end (drain), rather than abandoning them to a server-side timeout."""
    state = {"polls": 0}

    def router(method, url, **kwargs):
        if url.endswith("/stats"):
            return make_response(200, {"active_games": 0})
        if url.endswith("/queue"):
            return make_response(200, {"status": "queued"})
        if url.endswith("/games/pending"):
            state["polls"] += 1
            if state["polls"] == 1:
                return make_response(200, [{**GAME, "game_id": "g1"}])
            if state["polls"] == 2:        # g2 was already in flight when the limit hit
                return make_response(200, [{**GAME, "game_id": "g2"}])
            return make_response(200, [])  # drained -> empty
        if url.endswith("/move"):
            return make_response(200, {"game_over": True, "result": {}})
        return make_response(200, {})

    client = GleeClient(api_key="k", base_url="https://example.com")
    client.session.request = MagicMock(side_effect=router)

    seen = []
    client.run(lambda g: seen.append(g["game_id"]) or {"decision": "accept"},
               game_families=["bargaining"], requeue=False, max_games=1, poll_interval=0)

    # max_games=1, yet g2 (already in flight) was still played to completion.
    assert seen == ["g1", "g2"]


@patch("glee_sdk.client.time.monotonic")
@patch("glee_sdk.client.time.sleep")
def test_run_stops_after_max_time_and_drains(sleep_mock, monotonic_mock):
    """max_time stops starting new games once elapsed, but finishes in-flight ones."""
    monotonic_mock.side_effect = [0.0, 100.0, 200.0, 300.0, 400.0]  # start, then per-iter

    def router(method, url, **kwargs):
        if url.endswith("/stats"):
            return make_response(200, {"active_games": 0})
        if url.endswith("/queue"):
            return make_response(200, {"status": "queued"})
        if url.endswith("/games/pending"):
            # An in-flight game is waiting even though time is already up.
            if not getattr(router, "served", False):
                router.served = True
                return make_response(200, [GAME])
            return make_response(200, [])
        if url.endswith("/move"):
            return make_response(200, {"game_over": True, "result": {}})
        return make_response(200, {})

    client = GleeClient(api_key="k", base_url="https://example.com")
    client.session.request = MagicMock(side_effect=router)

    seen = []
    client.run(lambda g: seen.append(g["game_id"]) or {"decision": "accept"},
               game_families=["bargaining"], requeue=False, max_time=5.0, poll_interval=0)

    # Past max_time at the first iteration, but the in-flight game still finished.
    assert seen == ["g1"]


@patch("glee_sdk.client.time.sleep")
def test_run_survives_strategy_exception(sleep_mock):
    client = make_client([
        make_response(200, {"status": "queued"}),  # queue
        make_response(200, [GAME]),                # pending #1
        KeyboardInterrupt(),                        # pending #2 -> clean exit
        make_response(200, {}),                     # DELETE queue (on exit)
    ])

    def strategy(game):
        raise RuntimeError("strategy blew up")

    # Must not propagate the strategy error; move() must never be attempted.
    client.run(strategy, game_families=["bargaining"], requeue=False, poll_interval=0)
    assert client.session.request.call_count == 4


@patch("glee_sdk.client.time.sleep")
def test_run_raises_when_competition_not_open(sleep_mock):
    body = {"detail": {"code": "competition_not_open", "message": "soon",
                       "competition_open_at": "2026-10-01T00:00:00Z"}}
    client = make_client([make_response(403, body)])
    with pytest.raises(CompetitionNotOpenError):
        client.run(lambda g: {}, game_families=["bargaining"], poll_interval=0)


# --- concurrency ---------------------------------------------------------

def test_run_rejects_invalid_concurrency():
    client = make_client([])
    with pytest.raises(ValueError):
        client.run(lambda g: {}, concurrency=0)


@patch("glee_sdk.client.time.sleep")
def test_run_concurrency_tops_up_and_processes_batch(sleep_mock):
    """concurrency>1 keeps the queue topped up (gated on active_games) and
    submits the whole pending batch in parallel."""
    lock = threading.Lock()
    state = {"pending_served": False, "moves": [], "queued": 0, "stats_calls": 0}

    def router(method, url, **kwargs):
        with lock:
            if url.endswith("/stats"):
                state["stats_calls"] += 1
                return make_response(200, {"active_games": 0})
            if url.endswith("/queue"):
                state["queued"] += 1
                return make_response(200, {"status": "queued"})
            if url.endswith("/games/pending"):
                if state["pending_served"]:
                    return make_response(200, [])
                state["pending_served"] = True
                return make_response(200, [
                    {**GAME, "game_id": gid} for gid in ("g1", "g2", "g3")
                ])
            if url.endswith("/move"):
                state["moves"].append(url)
                return make_response(200, {"game_over": True, "result": {}})
            return make_response(200, {})

    client = GleeClient(api_key="k", base_url="https://example.com")
    client.session.request = MagicMock(side_effect=router)

    seen = []
    client.run(lambda g: seen.append(g["game_id"]) or {"decision": "accept"},
               game_families=["bargaining"], concurrency=3, max_games=3, poll_interval=0)

    assert sorted(seen) == ["g1", "g2", "g3"]   # entire batch handled
    assert len(state["moves"]) == 3             # three moves submitted
    assert state["stats_calls"] >= 1            # consulted active-game count
    assert state["queued"] >= 1                 # re-queued to fill capacity


@patch("glee_sdk.client.time.sleep")
def test_run_skips_requeue_when_at_capacity(sleep_mock):
    """No top-up queueing when active games already meet the concurrency target."""
    lock = threading.Lock()
    state = {"queued": 0, "polls": 0}

    def router(method, url, **kwargs):
        with lock:
            if url.endswith("/stats"):
                return make_response(200, {"active_games": 5})  # over target
            if url.endswith("/queue"):
                if method == "POST":  # don't count the DELETE on exit
                    state["queued"] += 1
                return make_response(200, {"status": "queued"})
            if url.endswith("/games/pending"):
                state["polls"] += 1
                if state["polls"] >= 2:
                    raise KeyboardInterrupt()
                return make_response(200, [])
            return make_response(200, {})

    client = GleeClient(api_key="k", base_url="https://example.com")
    client.session.request = MagicMock(side_effect=router)
    client.run(lambda g: {}, game_families=["bargaining"], concurrency=2, poll_interval=0)

    assert state["queued"] == 1  # only the pre-loop join; no top-up at capacity


# --- run() loop survives API errors (does not die mid-competition) -------

@patch("glee_sdk.client.time.sleep")
def test_run_survives_api_error_from_move(sleep_mock):
    """A non-429 GleeAPIError from move() (5xx, or a stale-state 4xx like
    "not your turn") must not kill the loop — it logs and keeps polling."""
    client = make_client([
        make_response(200, {"status": "queued"}),                 # queue
        make_response(200, [GAME]),                                # pending #1
        make_response(500, {"detail": {"code": "boom", "message": "kaboom"}}),  # move -> error
        KeyboardInterrupt(),                                       # pending #2 -> clean exit
        make_response(200, {}),                                    # DELETE queue (on exit)
    ])
    client.run(lambda g: {"decision": "accept"},
               game_families=["bargaining"], requeue=False, poll_interval=0)
    # All five calls happened: the move error did NOT propagate out of run().
    assert client.session.request.call_count == 5


@patch("glee_sdk.client.time.sleep")
def test_run_survives_rate_limit_exhaustion(sleep_mock):
    """A 429 that outlives the per-request retries surfaces as a GleeAPIError;
    the loop must back off and continue rather than crash."""
    client = make_client([
        make_response(200, {"status": "queued"}),                 # queue
        make_response(200, [GAME]),                                # pending #1
        make_response(429, headers={"Retry-After": "0"}),         # move retry 1
        make_response(429, headers={"Retry-After": "0"}),         # move retry 2
        make_response(429, headers={"Retry-After": "0"}),         # move retry 3 -> raise
        KeyboardInterrupt(),                                       # pending #2 -> clean exit
        make_response(200, {}),                                    # DELETE queue (on exit)
    ])
    client.run(lambda g: {"decision": "accept"},
               game_families=["bargaining"], requeue=False, poll_interval=0)
    assert client.session.request.call_count == 7  # survived the 429 burst


@patch("glee_sdk.client.time.sleep")
def test_run_throttles_requeue_while_idle(sleep_mock):
    """While idle (no games), top-up must be time-throttled, not fired every
    poll — otherwise polling + per-poll re-queue blows the request budget."""
    lock = threading.Lock()
    state = {"queued": 0, "polls": 0}

    def router(method, url, **kwargs):
        with lock:
            if url.endswith("/stats"):
                return make_response(200, {"active_games": 0})  # idle
            if url.endswith("/queue"):
                if method == "POST":  # don't count the DELETE on exit
                    state["queued"] += 1
                return make_response(200, {"status": "queued"})
            if url.endswith("/games/pending"):
                state["polls"] += 1
                if state["polls"] >= 8:
                    raise KeyboardInterrupt()
                return make_response(200, [])
            return make_response(200, {})

    client = GleeClient(api_key="k", base_url="https://example.com")
    client.session.request = MagicMock(side_effect=router)
    client.run(lambda g: {}, game_families=["bargaining", "negotiation", "persuasion"],
               concurrency=1, poll_interval=0)

    # 8 idle polls happen near-instantly (sleep mocked), all inside one
    # topup_interval. Without throttling we'd re-queue 3 families every poll
    # (~24 calls); throttled, it's the pre-loop join plus at most one top-up.
    assert state["polls"] >= 8
    assert state["queued"] <= 6


@patch("glee_sdk.client.time.sleep")
def test_run_batch_counting_survives_one_games_error(sleep_mock):
    """One game's transport error in a parallel batch must not discard the
    finished-count of the others (their moves already ran) — otherwise
    max_games overshoots and, here, run() would never stop."""
    lock = threading.Lock()
    state = {"served": False, "moves": []}

    def router(method, url, **kwargs):
        with lock:
            if url.endswith("/stats"):
                return make_response(200, {"active_games": 0})
            if url.endswith("/queue"):
                return make_response(200, {"status": "queued"})
            if url.endswith("/games/pending"):
                if state["served"]:
                    return make_response(200, [])
                state["served"] = True
                return make_response(200, [{**GAME, "game_id": "g1"},
                                           {**GAME, "game_id": "g2"}])
            if url.endswith("/move"):
                state["moves"].append(url)
                if "/g1/" in url:  # g1's move blows up; g2's still counts
                    return make_response(500, {"detail": {"code": "boom",
                                                          "message": "kaboom"}})
                return make_response(200, {"game_over": True, "result": {}})
            return make_response(200, {})

    client = GleeClient(api_key="k", base_url="https://example.com")
    client.session.request = MagicMock(side_effect=router)

    client.run(lambda g: {"decision": "accept"}, game_families=["bargaining"],
               requeue=False, max_games=1, concurrency=2, poll_interval=0)

    # Both moves were submitted, g2's completion was counted despite g1's
    # error, and run() reached max_games and returned.
    assert len(state["moves"]) == 2


# --- run() always leaves the matchmaking queue on exit --------------------

@patch("glee_sdk.client.time.sleep")
def test_run_leaves_queue_before_returning(sleep_mock):
    """run() must never exit with live queue entries — an idle-but-queued
    agent gets matched after exit and takes guaranteed timeout losses."""
    lock = threading.Lock()
    state = {"deletes": 0, "served": False}

    def router(method, url, **kwargs):
        with lock:
            if url.endswith("/queue") and method == "DELETE":
                state["deletes"] += 1
                return make_response(200, {"status": "left"})
            if url.endswith("/queue"):
                return make_response(200, {"status": "queued"})
            if url.endswith("/stats"):
                return make_response(200, {"active_games": 0})
            if url.endswith("/games/pending"):
                if state["served"]:
                    return make_response(200, [])
                state["served"] = True
                return make_response(200, [GAME])
            if url.endswith("/move"):
                return make_response(200, {"game_over": True, "result": {}})
            return make_response(200, {})

    client = GleeClient(api_key="k", base_url="https://example.com")
    client.session.request = MagicMock(side_effect=router)

    client.run(lambda g: {"decision": "accept"}, game_families=["bargaining"],
               requeue=False, max_games=1, poll_interval=0)
    assert state["deletes"] >= 1


@patch("glee_sdk.client.time.sleep")
def test_run_leaves_queue_on_keyboard_interrupt(sleep_mock):
    client = make_client([
        make_response(200, {"status": "queued"}),  # queue
        KeyboardInterrupt(),                        # pending -> Ctrl+C
        make_response(200, {}),                     # DELETE queue (on exit)
    ])
    client.run(lambda g: {}, game_families=["bargaining"], requeue=False,
               poll_interval=0)
    args, _ = client.session.request.call_args
    assert args == ("DELETE", "https://example.com/api/agent/queue")


@patch("glee_sdk.client.time.sleep")
def test_run_handles_ctrl_c_during_poll_sleep(sleep_mock):
    """A typical Ctrl+C lands during the poll sleep; it must exit gracefully
    (and still leave the queue), not escape as a raw traceback."""
    sleep_mock.side_effect = KeyboardInterrupt()
    client = make_client([
        make_response(200, {"status": "queued"}),  # queue
        make_response(200, []),                     # pending -> Ctrl+C in sleep
        make_response(200, {}),                     # DELETE queue (on exit)
    ])
    client.run(lambda g: {}, game_families=["bargaining"], requeue=False,
               poll_interval=2.0)
    args, _ = client.session.request.call_args
    assert args == ("DELETE", "https://example.com/api/agent/queue")


@patch("glee_sdk.client.time.sleep")
def test_run_exit_survives_leave_queue_failure(sleep_mock):
    """A failing DELETE /queue on exit is logged, not raised — it must not
    turn a graceful shutdown into a crash."""
    client = make_client([
        make_response(200, {"status": "queued"}),  # queue
        KeyboardInterrupt(),                        # pending -> Ctrl+C
        make_response(500, {"detail": {"code": "boom", "message": "kaboom"}}),
    ])
    client.run(lambda g: {}, game_families=["bargaining"], requeue=False,
               poll_interval=0)  # returns despite the failed leave_queue
