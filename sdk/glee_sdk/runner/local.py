"""Local simulation runner, ``LocalClient``, and deterministic schedule execution."""

from __future__ import annotations

import hashlib
import logging
import random
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

from glee_sdk.agents.base import BaseAgent, ensure_agent
from glee_sdk.agents.heuristic import HeuristicAgent
from glee_sdk.configs import all_configs, compute_config_hash, get_random_config
from glee_sdk.metrics.equilibrium import score_bargaining_spe_events
from glee_sdk.metrics.outcomes import score_outcomes
from glee_sdk.registry import get_family, list_families
from glee_sdk.runner.clocks import Clock, VirtualClock, WallClock
from glee_sdk.types import ContentPart, EmittedEvent, GameRecord, InputEvent, SeatInfo

if TYPE_CHECKING:
    from glee_sdk.datasets.bundle import GleeDataset

logger = logging.getLogger("glee_sdk.runner")


def infer_game_family(config: dict[str, Any]) -> str:
    """Infer a registered game family name from ``config`` keys."""
    if "game_family" in config:
        return str(config["game_family"])
    if "money_to_divide" in config or "delta_1" in config:
        return "bargaining"
    if "product_price_order" in config or "seller_value" in config:
        return "negotiation"
    if "is_seller_know_cv" in config or "seller_message_type" in config:
        return "persuasion"
    raise ValueError(
        "Could not infer game_family from config keys; pass game_family=... explicitly"
    )


def _extract_content_parts(
    action: dict[str, Any],
    bundle: GleeDataset | None = None,
) -> tuple[dict[str, Any], tuple[ContentPart, ...]]:
    """Extract optional ``_parts`` / ``attachments`` from an action dict."""
    cleaned = dict(action)
    raw_parts = cleaned.pop("_parts", None)
    if not raw_parts:
        return cleaned, ()

    parts: list[ContentPart] = []
    for item in raw_parts:
        if isinstance(item, ContentPart):
            part = item
        elif isinstance(item, dict):
            part = ContentPart(
                kind=str(item.get("kind", "binary")),
                text=item.get("text"),
                mime_type=item.get("mime_type"),
                data=item.get("data"),
                metadata=dict(item.get("metadata") or {}),
            )
        else:
            continue

        if bundle is not None and isinstance(part.data, (bytes, bytearray)) and part.ref is None:
            ref = bundle.store_asset(
                bytes(part.data),
                kind=part.kind,
                mime_type=part.mime_type or "application/octet-stream",
                metadata=part.metadata,
            )
            part = ContentPart(
                kind=part.kind,
                text=part.text,
                mime_type=part.mime_type,
                data=None,
                ref=ref,
                metadata=part.metadata,
            )
        parts.append(part)
    return cleaned, tuple(parts)


def play_game(
    config: dict[str, Any],
    player_1: BaseAgent | Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    player_2: BaseAgent | Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    *,
    players: dict[str, BaseAgent | Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
    game_family: str | None = None,
    game_id: str | None = None,
    seed: int | None = None,
    protocol: str = "platform",
    framing: str = "canonical",
    clock: Clock | str = "virtual",
    max_invalid_attempts: int = 5,
    record_invalid_attempts: bool = True,
    max_steps: int = 10_000,
    opponent_reveal_mode: str = "disclosed",
    collection: str = "local",
    source_platform: str = "glee_sdk_local",
    save_bundle: GleeDataset | str | Path | None = None,
) -> GameRecord:
    """Execute a complete game locally without a server and return its ``GameRecord``.

    Supports two-player games (``player_1``, ``player_2``), general N-seat games
    (``players={'player_1': ..., ...}``), sequential turn-based engines,
    simultaneous-stage engines, and clock-driven event engines.
    """
    fam_name = (game_family or infer_game_family(config)).strip().lower()
    spec = get_family(fam_name)
    engine = spec.engine

    seats = engine.players(config)
    if players is not None:
        agent_map = {
            seat: ensure_agent(players[seat], default_id=seat)
            for seat in seats
        }
    else:
        if len(seats) != 2 or player_1 is None or player_2 is None:
            raise ValueError(
                f"Provide player_1 and player_2 for 2-seat games, or players={{...}} for {seats}"
            )
        agent_map = {
            seats[0]: ensure_agent(player_1, default_id="player_1"),
            seats[1]: ensure_agent(player_2, default_id="player_2"),
        }

    bundle_obj: GleeDataset | None = None
    if save_bundle is not None:
        if isinstance(save_bundle, (str, Path)):
            from glee_sdk.datasets.bundle import GleeDataset

            bundle_obj = GleeDataset(save_bundle)
        else:
            bundle_obj = save_bundle

    rng = random.Random(seed)
    gid = game_id or (
        hashlib.sha256(f"{fam_name}:{seed}:{uuid.uuid4()}".encode()).hexdigest()[:16].upper()
        if seed is None
        else hashlib.sha256(
            f"{fam_name}:{compute_config_hash(config, fam_name)}:{seed}:{agent_map[seats[0]].agent_id}:{agent_map[seats[-1]].agent_id}".encode()
        ).hexdigest()[:16].upper()
    )

    if isinstance(clock, str):
        clk: Clock = WallClock() if clock == "wall" else VirtualClock()
    else:
        clk = clock

    roles_map = engine.roles(config)
    participants = tuple(
        agent_map[s].seat_info(s, roles_map.get(s, s)) for s in seats
    )

    eff_config = dict(config)
    if framing != "canonical":
        eff_config["framing"] = framing
    cfg_hash = compute_config_hash(eff_config, game_family=fam_name)

    def _opp_info_for(viewer: str) -> dict[str, Any]:
        if opponent_reveal_mode != "disclosed":
            return {"type": "hidden", "name": None}
        others = [p for p in participants if p.seat != viewer]
        if len(others) == 1:
            o = others[0]
            kind = "human" if o.kind == "human" else "agent"
            return {"type": kind, "name": o.agent_id}
        return {
            "type": "multi",
            "players": [{"seat": o.seat, "name": o.agent_id} for o in others],
        }

    started_utc = datetime.now(timezone.utc)
    wall_t0 = time.perf_counter()

    state, events = engine.init_game(
        config,
        rng=rng,
        protocol=protocol,
        framing=framing,
    )

    for s in seats:
        agent_map[s].on_game_start(
            {
                "game_id": gid,
                "game_family": fam_name,
                "your_player": s,
                "config": engine.get_player_config(config, s),
                "opponent": _opp_info_for(s),
            }
        )

    invalid_counts: dict[str, int] = {s: 0 for s in seats}
    last_errors: dict[str, dict[str, Any] | None] = {s: None for s in seats}
    pending_reactive: list[tuple[str, dict[str, Any], int | None]] = []
    aborted_reason: str | None = None
    steps = 0

    def _notify_observers(new_events: list[EmittedEvent]) -> None:
        for ev in new_events:
            if ev.event_kind == "invalid_attempt":
                continue
            ev_dict = ev.to_row(gid)
            for seat in seats:
                if seat == ev.actor or seat not in ev.visible_to:
                    continue
                view = engine.get_observation(
                    state,
                    seat,
                    game_id=gid,
                    opponent=_opp_info_for(seat),
                    t_ms=clk.now_ms(),
                )
                reaction = agent_map[seat].on_event(ev_dict, view)
                if reaction is not None and not engine.is_game_over(state):
                    pending_reactive.append((seat, reaction, ev.event_seq))

    _notify_observers(events)

    while not engine.is_game_over(state) and steps < max_steps:
        steps += 1
        now_ms = clk.now_ms()
        wakeup_ms = engine.next_wakeup_ms(state)

        # 1. Process any immediate reactive action queued from on_event():
        if pending_reactive:
            actor, raw_action, trig_seq = pending_reactive.pop(0)
            if actor in engine.eligible_actors(state, now_ms):
                tele = agent_map[actor].pop_telemetry()
                clean_act, parts = _extract_content_parts(raw_action, bundle_obj)
                inp = InputEvent(
                    kind="action",
                    t_ms=now_ms,
                    actor=actor,
                    action=clean_act,
                    content=parts,
                    observed_seq=trig_seq,
                    supersedes_seq=trig_seq,
                    started_at_ms=now_ms,
                    ended_at_ms=now_ms,
                    latency_ms=0,
                    telemetry=tele,
                )
                ok, err, state, new_evs = engine.step(state, inp)
                if ok:
                    last_errors[actor] = None
                    events.extend(new_evs)
                    _notify_observers(new_evs)
                    continue

        eligible = sorted(engine.eligible_actors(state, now_ms))
        acted_this_pass = False

        # 2. Poll eligible seats:
        for actor in eligible:
            if engine.is_game_over(state):
                break
            obs_seq = events[-1].event_seq if events else None
            obs = engine.get_observation(
                state,
                actor,
                game_id=gid,
                opponent=_opp_info_for(actor),
                t_ms=clk.now_ms(),
                last_error=last_errors[actor],
            )
            t_start_ms = clk.now_ms()
            call_wall_0 = time.perf_counter()
            raw_action = agent_map[actor].act(obs)
            call_latency_ms = int((time.perf_counter() - call_wall_0) * 1000)

            if isinstance(clk, VirtualClock):
                clk.advance_by(max(1, clk.default_step_ms))
            t_end_ms = clk.now_ms()

            if raw_action is None:
                # Seat chose to wait / hold in an open-clock stage.
                continue

            tele = agent_map[actor].pop_telemetry()
            tele.setdefault("prompt_format", "stateless_turn")
            tele.setdefault("prompt_rendered", obs["prompt"])

            if not isinstance(raw_action, dict):
                ok, err, new_evs = False, "Action must be a dict", []
                clean_act, parts = {"_raw": str(raw_action)}, ()
            else:
                clean_act, parts = _extract_content_parts(raw_action, bundle_obj)
                inp = InputEvent(
                    kind="action",
                    t_ms=t_end_ms,
                    actor=actor,
                    action=clean_act,
                    content=parts,
                    observed_seq=obs_seq,
                    started_at_ms=t_start_ms,
                    ended_at_ms=t_end_ms,
                    latency_ms=call_latency_ms,
                    telemetry=tele,
                )
                ok, err, state, new_evs = engine.step(state, inp)

            if ok:
                acted_this_pass = True
                last_errors[actor] = None
                events.extend(new_evs)
                _notify_observers(new_evs)
                # In sequential games, break to re-evaluate eligible_actors cleanly:
                if engine.interaction_mode == "turn_based":
                    break
            else:
                invalid_counts[actor] += 1
                rem = max_invalid_attempts - invalid_counts[actor]
                last_errors[actor] = {"error": err, "attempts_left": max(rem, 0)}
                if record_invalid_attempts:
                    seq_idx = int(state.get("_next_seq", len(events)))
                    inv_ev = EmittedEvent(
                        event_seq=seq_idx,
                        t_game_ms=t_end_ms,
                        stage=str(state.get("stage", "main")),
                        round=state.get("round"),
                        phase=str(state.get("phase", "")),
                        event_kind="invalid_attempt",
                        actor=actor,
                        channel=f"error:{actor}",
                        visible_to=(actor,),
                        action_type="invalid",
                        action=clean_act if isinstance(clean_act, dict) else {},
                        annotations={"error": err, "attempts_left": max(rem, 0)},
                        latency_ms=call_latency_ms,
                        move_source=str(tele.get("move_source", agent_map[actor].kind)),
                        prompt_format=tele.get("prompt_format"),
                        prompt_rendered=tele.get("prompt_rendered"),
                        raw_model_output=tele.get("raw_model_output"),
                        reasoning_trace=tele.get("reasoning_trace"),
                        retry_count=invalid_counts[actor],
                    )
                    events.append(inv_ev)
                    state = dict(state)
                    state["_next_seq"] = seq_idx + 1

                if invalid_counts[actor] >= max_invalid_attempts:
                    aborted_reason = "invalid_moves_exceeded"
                    break
                acted_this_pass = True
                break

        if aborted_reason is not None:
            break

        # 3. If no actor submitted (or a clock deadline arrived), fire autonomous clock wakeup:
        wakeup_ms = engine.next_wakeup_ms(state)
        if not engine.is_game_over(state) and wakeup_ms is not None:
            if not acted_this_pass or clk.now_ms() >= wakeup_ms:
                clk.advance_to(wakeup_ms)
                ok_clk, _, state, clk_evs = engine.step(
                    state,
                    InputEvent(kind="clock_tick", t_ms=clk.now_ms(), actor="clock"),
                )
                if ok_clk and clk_evs:
                    events.extend(clk_evs)
                    _notify_observers(clk_evs)
                    continue

        if not acted_this_pass and wakeup_ms is None and not pending_reactive:
            aborted_reason = "stalled"
            break

    if engine.is_game_over(state):
        result = dict(engine.get_result(state))
        out_label = str(result.get("outcome", "completed"))
        if out_label in ("no_deal", "deadline_no_deal"):
            status = "no_deal"
        elif out_label == "walked_away":
            status = "walkaway"
        else:
            status = "completed"
    else:
        reason = aborted_reason or "max_steps_exceeded"
        result = dict(engine.finalize_incomplete(state, reason))
        status = "invalid_aborted" if reason == "invalid_moves_exceeded" else "timeout"

    # Ensure canonical payoffs dict is populated alongside dyadic keys:
    if "payoffs" not in result:
        result["payoffs"] = {
            s: float(result.get(f"{s}_payoff", 0.0)) for s in seats
        }

    # Re-number event_seq strictly 0..N-1 in causal emission order:
    for idx, ev in enumerate(events):
        ev.event_seq = idx

    # Attach SPE reference annotations on bargaining games automatically:
    if fam_name == "bargaining":
        score_bargaining_spe_events(config, events, result)

    outcomes = score_outcomes(fam_name, config, result)
    has_fallback = any(e.move_source == "heuristic_fallback" for e in events)
    completed_utc = datetime.now(timezone.utc)
    wall_duration_ms = int((time.perf_counter() - wall_t0) * 1000)

    rounds_done = int(
        result.get("agreed_round")
        or result.get("rounds_played")
        or len(state.get("history", []))
        or (state.get("round", 1) if status == "completed" else 0)
    )

    exclusions: list[str] = []
    if status in ("invalid_aborted", "timeout"):
        exclusions.append(status)
    if has_fallback:
        exclusions.append("fallback_move_used")

    record = GameRecord(
        game_id=gid,
        collection=collection,
        source_platform=source_platform,
        game_family=fam_name,
        config=dict(config),
        config_hash=cfg_hash,
        protocol=protocol,
        interaction_mode=engine.interaction_mode,
        framing=framing,
        seed=seed,
        started_at_utc=started_utc,
        completed_at_utc=completed_utc,
        duration_ms=wall_duration_ms,
        status=status,
        participants=participants,
        result=result,
        outcomes=outcomes,
        events=events,
        included_in_main_analysis=(len(exclusions) == 0),
        exclusion_reasons=exclusions,
        has_fallback_moves=has_fallback,
        opponent_reveal_mode=opponent_reveal_mode,
        stages_completed=1,
        rounds_completed=rounds_done,
    )

    for s in seats:
        agent_map[s].on_game_end(
            {
                "game_id": gid,
                "game_family": fam_name,
                "your_player": s,
                "status": status,
                "result": engine.filter_result_for_player(result, s),
                "outcomes": outcomes,
            }
        )

    if bundle_obj is not None:
        bundle_obj.append_game(record)

    return record


class LocalClient:
    """Offline drop-in counterpart to ``GleeClient`` for agent testing and local play.

    Accepts the exact same ``strategy(game: dict) -> dict`` function or ``BaseAgent``
    as ``GleeClient.run()``, allowing seamless offline development before deploying
    to a live competition server.
    """

    def __init__(
        self,
        opponent: BaseAgent | Callable[[dict[str, Any]], dict[str, Any]] | Sequence[Any] | None = None,
        *,
        preset: str = "competition",
        protocol: str = "platform",
        framing: str = "canonical",
        seed: int | None = None,
        seat: str = "random",
        opponent_reveal_mode: str = "random",
        max_invalid_attempts: int = 5,
        record_invalid_attempts: bool = True,
        collection: str = "local",
        save_dir: str | Path | None = None,
    ):
        if opponent is None:
            self.opponents: list[BaseAgent] = [HeuristicAgent()]
        elif isinstance(opponent, Sequence) and not isinstance(opponent, (str, bytes)):
            self.opponents = [ensure_agent(o) for o in opponent]
        else:
            self.opponents = [ensure_agent(opponent)]

        self.preset = preset
        self.protocol = protocol
        self.framing = framing
        self.seed = seed
        self.seat = seat
        self.opponent_reveal_mode = opponent_reveal_mode
        self.max_invalid_attempts = max_invalid_attempts
        self.record_invalid_attempts = record_invalid_attempts
        self.collection = collection
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self._rng = random.Random(seed)
        self.records: list[GameRecord] = []
        self._focal_seats: dict[str, str] = {}

    def stats(self) -> dict[str, Any]:
        """Return summary statistics over games played by this ``LocalClient``."""
        by_fam: dict[str, list[float]] = {}
        by_fam_payoff: dict[str, list[float]] = {}
        for rec in self.records:
            f_seat = self._focal_seats.get(rec.game_id, "player_1")
            sgs = rec.self_gains
            by_fam.setdefault(rec.game_family, []).append(
                float(sgs.get(f_seat) or 0.0)
            )
            by_fam_payoff.setdefault(rec.game_family, []).append(
                float(rec.payoffs.get(f_seat) or 0.0)
            )
        return {
            "games_completed": len(self.records),
            "active_games": 0,
            "families": {
                fam: {
                    "games_played": len(vals),
                    "mean_self_gain": sum(vals) / len(vals),
                    "mean_payoff": sum(by_fam_payoff[fam]) / len(by_fam_payoff[fam]),
                }
                for fam, vals in by_fam.items()
            },
        }

    def run(
        self,
        strategy: BaseAgent | Callable[[dict[str, Any]], dict[str, Any]],
        game_families: list[str] | None = None,
        poll_interval: float = 0.0,
        max_games: int | None = 30,
        max_time: float | None = None,
        requeue: bool = True,
        concurrency: int = 1,
    ) -> list[GameRecord]:
        """Play local games matching ``GleeClient.run()``'s signature and return ``GameRecord``s."""
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if max_games is None and max_time is None:
            raise ValueError("LocalClient.run requires at least one of max_games or max_time")

        families = list(game_families) if game_families is not None else list_families()
        if not families:
            return []
        focal = ensure_agent(strategy, default_id="focal_agent")

        bundle = None
        if self.save_dir is not None:
            from glee_sdk.datasets.bundle import GleeDataset

            bundle = GleeDataset(self.save_dir)

        start = time.monotonic()
        cap: int | None = max_games
        if not requeue:
            cap = min(cap, len(families)) if cap is not None else len(families)

        next_idx = 0

        def _make_next_spec() -> tuple[str, dict[str, Any], BaseAgent, str, str, int]:
            nonlocal next_idx
            fam = families[next_idx % len(families)]
            next_idx += 1
            _, cfg = get_random_config(fam, preset=self.preset, rng=self._rng)
            opp = self._rng.choice(self.opponents)
            focal_seat = (
                self._rng.choice(("player_1", "player_2"))
                if self.seat == "random"
                else self.seat
            )
            reveal = (
                self._rng.choice(("disclosed", "hidden"))
                if self.opponent_reveal_mode == "random"
                else self.opponent_reveal_mode
            )
            game_seed = self._rng.randint(0, 2**31 - 1)
            return fam, cfg, opp, focal_seat, reveal, game_seed

        def _time_left() -> bool:
            return max_time is None or (time.monotonic() - start) < max_time

        def _run_one(item: tuple[str, dict[str, Any], BaseAgent, str, str, int]) -> tuple[GameRecord, str]:
            fam, cfg, opp, f_seat, rev, g_seed = item
            p1, p2 = (focal, opp) if f_seat == "player_1" else (opp, focal)
            rec = play_game(
                cfg,
                player_1=p1,
                player_2=p2,
                game_family=fam,
                seed=g_seed,
                protocol=self.protocol,
                framing=self.framing,
                max_invalid_attempts=self.max_invalid_attempts,
                record_invalid_attempts=self.record_invalid_attempts,
                opponent_reveal_mode=rev,
                collection=self.collection,
                save_bundle=bundle,
            )
            return rec, f_seat

        out: list[GameRecord] = []
        if concurrency == 1:
            while (cap is None or len(out) < cap) and (len(out) == 0 or _time_left()):
                if len(out) == 0 and max_time is not None and max_time <= 0:
                    break
                if len(out) > 0 and not _time_left():
                    break
                if len(out) == 0 and not _time_left():
                    break
                rec, f_seat = _run_one(_make_next_spec())
                self._focal_seats[rec.game_id] = f_seat
                out.append(rec)
        else:
            submitted = 0
            in_flight: set[Future[tuple[GameRecord, str]]] = set()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                while True:
                    while (
                        len(in_flight) < concurrency
                        and (cap is None or submitted < cap)
                        and _time_left()
                    ):
                        in_flight.add(pool.submit(_run_one, _make_next_spec()))
                        submitted += 1
                    if not in_flight:
                        break
                    done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in done:
                        rec, f_seat = fut.result()
                        self._focal_seats[rec.game_id] = f_seat
                        out.append(rec)

        self.records.extend(out)
        return out


def run_schedule(
    agents: Sequence[BaseAgent | Callable[[dict[str, Any]], dict[str, Any]]],
    *,
    game_families: Sequence[str] | None = None,
    preset: str = "paper",
    configs_per_pair: int | None = None,
    include_self_play: bool = True,
    protocol: str = "platform",
    framing: str = "canonical",
    seed: int = 42,
    concurrency: int = 1,
    collection: str = "experiment",
    save_dir: str | Path | None = None,
    compact_on_finish: bool = True,
) -> list[GameRecord]:
    """Run a deterministic, seed-reproducible multi-agent schedule with crash-safe resumption.

    When ``save_dir`` is provided, completed ``game_id``s already present in the
    bundle are skipped automatically so interrupted experiments resume seamlessly.
    """
    resolved_agents = [ensure_agent(a) for a in agents]
    families = list(game_families) if game_families is not None else list_families()
    rng = random.Random(seed)

    bundle = None
    existing_ids: set[str] = set()
    if save_dir is not None:
        from glee_sdk.datasets.bundle import GleeDataset

        bundle = GleeDataset(save_dir)
        existing_ids = bundle.existing_game_ids()

    tasks: list[tuple[str, str, dict[str, Any], BaseAgent, BaseAgent, int]] = []
    for fam in families:
        pool_cfgs = all_configs(fam, preset=preset)
        for i, a1 in enumerate(resolved_agents):
            for j, a2 in enumerate(resolved_agents):
                if not include_self_play and i == j:
                    continue
                if configs_per_pair is not None and configs_per_pair < len(pool_cfgs):
                    chosen = rng.sample(pool_cfgs, configs_per_pair)
                else:
                    chosen = list(pool_cfgs)

                for slot_idx, cfg in enumerate(chosen):
                    g_seed = rng.randint(0, 2**31 - 1)
                    cfg_h = compute_config_hash(cfg, game_family=fam)
                    gid = hashlib.sha256(
                        f"sched:{collection}:{fam}:{cfg_h}:{i}:{a1.agent_id}:{j}:{a2.agent_id}:{slot_idx}:{seed}".encode()
                    ).hexdigest()[:16].upper()
                    if gid in existing_ids:
                        continue
                    tasks.append((gid, fam, cfg, a1, a2, g_seed))

    def _exec(task: tuple[str, str, dict[str, Any], BaseAgent, BaseAgent, int]) -> GameRecord:
        gid, fam, cfg, a1, a2, g_seed = task
        return play_game(
            cfg,
            player_1=a1,
            player_2=a2,
            game_family=fam,
            game_id=gid,
            seed=g_seed,
            protocol=protocol,
            framing=framing,
            collection=collection,
            save_bundle=bundle,
        )

    records: list[GameRecord] = []
    if concurrency <= 1:
        for t in tasks:
            records.append(_exec(t))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_exec, t) for t in tasks]
            for fut in as_completed(futs):
                records.append(fut.result())

    if bundle is not None and compact_on_finish:
        bundle.compact()

    return records
