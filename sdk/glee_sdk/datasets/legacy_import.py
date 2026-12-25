"""Importer converting legacy GLEE directory trees (``config.json`` + ``game.csv``) into ``GleeDataset``."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from glee_sdk.configs import INFINITE_HORIZON, compute_config_hash
from glee_sdk.datasets.bundle import GleeDataset, build_config_row
from glee_sdk.datasets.schema import COLLECTION_GROUPS, resolve_collections
from glee_sdk.engine.base import HORIZON_DISCLOSURE_MAX
from glee_sdk.metrics.equilibrium import score_bargaining_spe_events
from glee_sdk.metrics.outcomes import score_outcomes
from glee_sdk.types import EmittedEvent, GameRecord, SeatInfo

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\-\s]{7,}\d)(?!\d)")
_SEED_RE = re.compile(r"(?:^|[_\-/])seed[_\-=]?(\d+)(?:$|[_\-/])", re.IGNORECASE)
_NULL_TOKENS = frozenset({"", "none", "null", "nan", "na", "<na>"})


def scrub_text_pii(
    text: str | None,
    *,
    name_replacements: dict[str, str] | None = None,
) -> str | None:
    """Scrub emails, phone numbers, and participant-entered names from free text."""
    if text is None:
        return None
    stripped = text.strip()
    if stripped.lower() in _NULL_TOKENS:
        return None
    out = _EMAIL_RE.sub("[EMAIL]", stripped)
    out = _PHONE_RE.sub("[PHONE]", out)
    if name_replacements:
        for custom_name, canonical_name in name_replacements.items():
            if custom_name and custom_name not in ("Alice", "Bob") and len(custom_name) >= 2:
                pattern = re.compile(rf"\b{re.escape(custom_name)}\b", re.IGNORECASE)
                out = pattern.sub(canonical_name, out)
    return out


def _cell(row: dict[str, Any], key: str) -> str:
    val = row.get(key)
    # Numeric cells (from Parquet) may be 0 / 0.0, which must not read as empty:
    raw = "" if val is None else str(val).strip()
    if raw.lower() in _NULL_TOKENS:
        return ""
    return raw


def _msg_cell(row: dict[str, Any], key: str = "message") -> str | None:
    raw = row.get(key)
    if raw is None:
        return None
    s = str(raw).strip()
    if s.lower() in _NULL_TOKENS:
        return None
    return s


def _parse_seat_info(
    seat: str,
    default_role: str,
    p_type: str,
    p_args: dict[str, Any],
    *,
    anon_salt: str = "glee-import",
) -> tuple[SeatInfo, str]:
    """Extract ``(SeatInfo, public_name_in_csv)`` from legacy ``config.json`` player fields."""
    pub_name = str(p_args.get("public_name") or ("Alice" if seat == "player_1" else "Bob")).strip()
    p_type_low = str(p_type or "").strip().lower()
    raw_model = str(p_args.get("model_name") or "").strip()
    model_low = raw_model.lower()
    mkw = dict(p_args.get("model_kwargs") or {})

    # oTree_LLM in the single-opponent human cohort denotes the LLM counterpart (gemini-1.5-flash),
    # whereas player_type == "otree" denotes the human crowdworker.
    is_otree_llm = p_type_low == "otree_llm" or model_low == "otree_llm"
    is_human = (
        not is_otree_llm
        and (
            p_type_low in ("human", "otree", "otree_human", "prolific", "mturk")
            or model_low in ("human", "otree", "prolific", "mturk")
            or ("human" in p_type_low and "llm" not in p_type_low)
        )
    )

    if is_human:
        raw_hid = str(
            p_args.get("human_id")
            or p_args.get("participant_code")
            or p_args.get("user_hash")
            or pub_name
        )
        p_hash = (
            raw_hid
            if re.fullmatch(r"[0-9a-f]{12,64}", raw_hid)
            else hashlib.sha256(f"{anon_salt}:{raw_hid}".encode()).hexdigest()[:12]
        )
        h_source = str(
            p_args.get("human_source")
            or ("otree" if p_type_low == "otree" or "otree" in p_type_low else "human")
        )
        agent_id = f"human_{h_source}"
        return (
            SeatInfo(
                seat=seat,
                role=default_role,
                kind="human",
                agent_id=agent_id,
                participant_hash=p_hash,
                metadata={"human_source": h_source},
            ),
            pub_name,
        )

    if is_otree_llm:
        model_name = str(
            p_args.get("real_model_name")
            or p_args.get("llm_model")
            or "google/gemini-1.5-flash"
        )
    else:
        model_name = raw_model or str(p_type or "unknown")

    short_model = model_name.split("/")[-1]
    t_budget = mkw.get("thinking_budget")
    if isinstance(mkw.get("thinking"), dict):
        t_budget = mkw["thinking"].get("budget_tokens", t_budget)
    r_effort = mkw.get("reasoning_effort")

    if t_budget is not None:
        r_mode = "budget_tokens"
        arm_id = f"{short_model}-t{t_budget}"
    elif r_effort is not None:
        r_mode = "effort_level"
        arm_id = f"{short_model}-{r_effort}"
    else:
        r_mode = "none"
        arm_id = short_model

    provider = model_name.split("/", 1)[0] if "/" in model_name else None
    return (
        SeatInfo(
            seat=seat,
            role=default_role,
            kind="llm",
            agent_id=arm_id,
            base_model=short_model,
            provider=provider,
            reasoning_mode=r_mode,
            reasoning_budget=int(t_budget) if t_budget is not None else None,
            reasoning_effort=str(r_effort) if r_effort is not None else None,
        ),
        pub_name,
    )


def _is_web_cohort(cfg_raw: dict[str, Any], game_dir: Path, collection: str | None = None) -> bool:
    """True for games played on the web platform (``human_vs_llm_v2`` and competition exports).

    Those games use one stateless prompt per turn and a counter-offer row after a rejection.
    """
    if collection == "human_vs_llm_v2" or "human_vs_llm_v2" in game_dir.as_posix().lower():
        return True
    if "competition" in str(cfg_raw.get("source", "")).lower() or "competition_meta" in cfg_raw:
        return True
    if "is_intro_game" in cfg_raw:
        return True
    return any(
        isinstance(cfg_raw.get(f"player_{i}_args"), dict) and "human_id" in cfg_raw[f"player_{i}_args"]
        for i in (1, 2)
    )


def _infer_collection(
    game_dir: Path,
    cfg_raw: dict[str, Any],
    s1: SeatInfo,
    s2: SeatInfo,
    dt_parsed: datetime | None,
) -> str:
    path_low = game_dir.as_posix().lower()
    has_human = s1.kind == "human" or s2.kind == "human"
    if has_human:
        if _is_web_cohort(cfg_raw, game_dir):
            return "human_vs_llm_v2"
        return "human_vs_llm"

    exp_low = str(cfg_raw.get("experiment_name") or "").lower()
    if "naturalistic" in path_low or "naturalistic" in exp_low:
        return "naturalistic_framing"
    if "llm_vs_llm_v2" in path_low:
        return "llm_vs_llm_v2"
    if "llm_vs_llm" in path_low:
        return "llm_vs_llm"
    if dt_parsed is not None:
        return "llm_vs_llm_v2" if dt_parsed.year >= 2026 else "llm_vs_llm"
    return "local"


def _extract_seed_and_meta(
    game_dir: Path,
    cfg_raw: dict[str, Any],
    raw_game_args: dict[str, Any],
    normalized_max_rounds: bool,
) -> tuple[int | None, dict[str, Any]]:
    seed_val: int | None = None
    if cfg_raw.get("seed") is not None:
        try:
            seed_val = int(cfg_raw["seed"])
        except (TypeError, ValueError):
            seed_val = None

    exp_name = cfg_raw.get("experiment_name")
    if seed_val is None and exp_name:
        m = _SEED_RE.search(str(exp_name))
        if m:
            seed_val = int(m.group(1))
    if seed_val is None:
        m = _SEED_RE.search(game_dir.as_posix())
        if m:
            seed_val = int(m.group(1))

    meta: dict[str, Any] = {}
    for key in (
        "experiment_name",
        "date",
        "session_code",
        "otree_session",
        "competition_meta",
        "selection",
        "is_intro_game",
        "prior_family_games",
        "ai_assist_events",
        "result_outcome",
        "source",
    ):
        if cfg_raw.get(key) is not None:
            meta[key] = cfg_raw[key]
    for side in (1, 2):
        p_args = cfg_raw.get(f"player_{side}_args")
        if isinstance(p_args, dict):
            for k in ("session_code", "subsession_id", "agent_public_id"):
                if p_args.get(k) is not None:
                    meta.setdefault(k, p_args[k])
    if normalized_max_rounds:
        meta["raw_max_rounds"] = raw_game_args.get("max_rounds")
    return seed_val, meta


def _read_seat_logs(game_dir: Path, seat_idx: int) -> list[tuple[str, str]]:
    log_path = game_dir / f"log_player_{seat_idx}.csv"
    if not log_path.exists():
        return []
    out: list[tuple[str, str]] = []
    with open(log_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.append((row.get("prompt") or "", row.get("response") or ""))
    return out


def parse_legacy_game_dir(
    game_dir: Path,
    *,
    game_id: str | None = None,
    collection: str | None = None,
    source_platform: str | None = None,
    anonymize_names: bool = True,
) -> GameRecord:
    """Parse one legacy GLEE game directory into a canonical ``GameRecord``."""
    cfg_raw = json.loads((game_dir / "config.json").read_text(encoding="utf-8"))
    with open(game_dir / "game.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not game_id:
        if game_dir.name.startswith("."):
            game_id = hashlib.sha256(game_dir.as_posix().encode()).hexdigest()[:16].upper()
        else:
            game_id = game_dir.name
    return parse_legacy_game(
        cfg_raw,
        rows,
        _read_seat_logs(game_dir, 1),
        _read_seat_logs(game_dir, 2),
        game_id=game_id,
        path_hint=game_dir,
        collection=collection,
        source_platform=source_platform,
        anonymize_names=anonymize_names,
    )


def parse_legacy_game(
    cfg_raw: dict[str, Any],
    rows: list[dict[str, Any]],
    logs_1: list[tuple[str, str]],
    logs_2: list[tuple[str, str]],
    *,
    game_id: str,
    path_hint: Path | None = None,
    collection: str | None = None,
    source_platform: str | None = None,
    anonymize_names: bool = True,
) -> GameRecord:
    """Convert one game in the original GLEE format into a canonical ``GameRecord``.

    ``cfg_raw`` is the game's ``config.json``; ``rows`` are its ``game.csv`` rows
    (dicts of cell values, in order); ``logs_1``/``logs_2`` are each player's
    ``(prompt, response)`` pairs, in order.
    """
    game_dir = path_hint if path_hint is not None else Path(game_id)
    family = str(cfg_raw["game_type"]).strip().lower()
    raw_game_args = dict(cfg_raw["game_args"])
    game_args = dict(raw_game_args)
    # The naturalistic-framing games record their prompt style inside game_args; it is a framing, not a game parameter:
    prompt_style = str(game_args.pop("prompt_style", "") or "").strip().lower()
    framing = "naturalistic_business" if prompt_style.startswith("naturalistic") else "canonical"

    # Normalize undisclosed horizons (e.g. max_rounds=30 in legacy oTree negotiation) to INFINITE_HORIZON=99
    # for canonical grid hashing while retaining raw_max_rounds for completion checks and metadata:
    raw_max_rounds = int(raw_game_args.get("max_rounds", INFINITE_HORIZON)) if family in ("bargaining", "negotiation") else 0
    normalized_mr = False
    if family in ("bargaining", "negotiation") and raw_max_rounds > HORIZON_DISCLOSURE_MAX:
        if int(game_args["max_rounds"]) != INFINITE_HORIZON:
            normalized_mr = True
        game_args["max_rounds"] = INFINITE_HORIZON

    roles_by_family = {
        "bargaining": ("alice", "bob"),
        "negotiation": ("seller", "buyer"),
        "persuasion": ("seller", "buyer"),
    }
    r1, r2 = roles_by_family.get(family, ("player_1", "player_2"))
    s1, pub1 = _parse_seat_info(
        "player_1",
        r1,
        str(cfg_raw.get("player_1_type", "")),
        dict(cfg_raw.get("player_1_args") or {}),
    )
    s2, pub2 = _parse_seat_info(
        "player_2",
        r2,
        str(cfg_raw.get("player_2_type", "")),
        dict(cfg_raw.get("player_2_args") or {}),
    )

    name_to_seat = {
        "Alice": "player_1",
        "alice": "player_1",
        "player_1": "player_1",
        "the seller": "player_1",
        "seller": "player_1",
        pub1: "player_1",
        "Bob": "player_2",
        "bob": "player_2",
        "player_2": "player_2",
        "the buyer": "player_2",
        "buyer": "player_2",
        pub2: "player_2",
    }
    replacements = {pub1: "Alice", pub2: "Bob"} if anonymize_names else None

    log_cursors = {"player_1": 0, "player_2": 0}
    logs_map = {"player_1": logs_1, "player_2": logs_2}

    def _pop_log(seat: str) -> tuple[str | None, str | None]:
        idx = log_cursors[seat]
        seq_list = logs_map[seat]
        if idx < len(seq_list):
            log_cursors[seat] = idx + 1
            p_txt, r_txt = seq_list[idx]
            if anonymize_names:
                p_txt = scrub_text_pii(p_txt, name_replacements=replacements) or ""
                r_txt = scrub_text_pii(r_txt, name_replacements=replacements) or ""
            return p_txt, r_txt
        return None, None

    is_comp = _is_web_cohort(cfg_raw, game_dir, collection)
    p_fmt = "stateless_turn" if is_comp else "chat_incremental"
    events: list[EmittedEvent] = []
    seq = 0
    result: dict[str, Any] = {}
    extra_exclusions: list[str] = []

    if family == "bargaining":
        offers: dict[int, tuple[float, float]] = {}
        agreed = False
        walked = False
        allow_msg = bool(game_args.get("messages_allowed", False))
        for row in rows:
            p_raw = _cell(row, "player")
            seat = name_to_seat.get(p_raw, "player_2" if p_raw and p_raw != pub1 else "player_1")
            rnd = int(_cell(row, "round") or 1)
            a_str, b_str = _cell(row, "alice_gain"), _cell(row, "bob_gain")
            dec = _cell(row, "decision").lower()
            if dec not in ("accept", "reject", "walkaway"):
                dec = ""
            msg = scrub_text_pii(_msg_cell(row, "message"), name_replacements=replacements)

            if a_str and b_str:
                a_val, b_val = float(a_str), float(b_str)
                offers[rnd] = (a_val, b_val)
                p_txt, r_txt = _pop_log(seat)
                act_dict: dict[str, Any] = {"alice_gain": a_val, "bob_gain": b_val}
                ev_text: str | None = None
                ann: dict[str, Any] | None = None
                if msg:
                    if allow_msg:
                        act_dict["message"] = msg
                        ev_text = msg
                    else:
                        ann = {"stray_message": msg}
                events.append(
                    EmittedEvent(
                        event_seq=seq,
                        t_game_ms=None,
                        stage="main",
                        round=rnd,
                        phase="offer",
                        event_kind="action",
                        actor=seat,
                        channel="public",
                        visible_to=("player_1", "player_2"),
                        action_type="offer",
                        action=act_dict,
                        text=ev_text,
                        move_source=s1.kind if seat == "player_1" else s2.kind,
                        prompt_format=p_fmt if p_txt else None,
                        prompt_rendered=p_txt,
                        raw_model_output=r_txt,
                        annotations=ann,
                    )
                )
                seq += 1
                # Consume msg so if same row also carries dec, it isn't duplicated:
                msg = None

            if dec:
                p_txt, r_txt = _pop_log(seat)
                dec_act: dict[str, Any] = {"decision": dec}
                dec_text: str | None = None
                dec_ann: dict[str, Any] | None = None
                if msg:
                    if allow_msg:
                        dec_act["message"] = msg
                        dec_text = msg
                    else:
                        dec_ann = {"stray_message": msg}
                events.append(
                    EmittedEvent(
                        event_seq=seq,
                        t_game_ms=None,
                        stage="main",
                        round=rnd,
                        phase="decision",
                        event_kind="action",
                        actor=seat,
                        channel="public",
                        visible_to=("player_1", "player_2"),
                        action_type="decision",
                        action=dec_act,
                        text=dec_text,
                        move_source=s1.kind if seat == "player_1" else s2.kind,
                        prompt_format=p_fmt if p_txt else None,
                        prompt_rendered=p_txt,
                        raw_model_output=r_txt,
                        annotations=dec_ann,
                    )
                )
                seq += 1
                if dec == "accept" and rnd in offers:
                    ag, bg = offers[rnd]
                    d1 = float(game_args["delta_1"]) ** (rnd - 1)
                    d2 = float(game_args["delta_2"]) ** (rnd - 1)
                    result = {
                        "outcome": "agreement",
                        "agreed_round": rnd,
                        "agreed_player_1_gain": ag,
                        "agreed_player_2_gain": bg,
                        "player_1_payoff": round(ag * d1, 2),
                        "player_2_payoff": round(bg * d2, 2),
                    }
                    agreed = True
                elif dec == "walkaway":
                    result = {
                        "outcome": "walked_away",
                        "walked_away_by": seat,
                        "player_1_payoff": 0.0,
                        "player_2_payoff": 0.0,
                    }
                    walked = True

        if not agreed and not walked:
            last_rnd = max((int(_cell(r, "round") or 0) for r in rows), default=0)
            outcome_lbl = str(
                cfg_raw.get("result_outcome")
                or ("no_deal" if last_rnd >= raw_max_rounds else "incomplete")
            )
            result = {
                "outcome": outcome_lbl,
                "player_1_payoff": 0.0,
                "player_2_payoff": 0.0,
            }

    elif family == "negotiation":
        scale = float(game_args["product_price_order"])
        s_val = float(game_args["seller_value"]) * scale
        b_val = float(game_args["buyer_value"]) * scale
        allow_msg = bool(game_args.get("messages_allowed", False))
        last_price: float | None = None
        last_rnd = 1
        settled = False
        n_offer_rows = 0
        n_decision_rows = 0
        n_orphan_msg_rows = 0
        idx = 0
        while idx < len(rows):
            row = rows[idx]
            p_raw = _cell(row, "player")
            seat = name_to_seat.get(p_raw, "player_2" if p_raw and p_raw != pub1 else "player_1")
            rnd = int(_cell(row, "round") or 1)
            last_rnd = rnd
            price_str = _cell(row, "product_price")
            dec = _cell(row, "decision")
            msg = scrub_text_pii(_msg_cell(row, "message"), name_replacements=replacements)

            if price_str and not dec:
                n_offer_rows += 1
                p_val = float(price_str)
                last_price = p_val
                p_txt, r_txt = _pop_log(seat)
                act_d: dict[str, Any] = {"product_price": p_val}
                ev_text = None
                ann = None
                if msg:
                    if allow_msg:
                        act_d["message"] = msg
                        ev_text = msg
                    else:
                        ann = {"stray_message": msg}
                events.append(
                    EmittedEvent(
                        event_seq=seq,
                        t_game_ms=None,
                        stage="main",
                        round=rnd,
                        phase="offer",
                        event_kind="action",
                        actor=seat,
                        channel="public",
                        visible_to=("player_1", "player_2"),
                        action_type="offer",
                        action=act_d,
                        text=ev_text,
                        move_source=s1.kind if seat == "player_1" else s2.kind,
                        prompt_format=p_fmt if p_txt else None,
                        prompt_rendered=p_txt,
                        raw_model_output=r_txt,
                        annotations=ann,
                    )
                )
                seq += 1
            elif dec:
                n_decision_rows += 1
                p_txt, r_txt = _pop_log(seat)
                act_dec: dict[str, Any] = {"decision": dec}
                if (
                    is_comp
                    and dec == "RejectOffer"
                    and idx + 1 < len(rows)
                    and _cell(rows[idx + 1], "product_price")
                    and not _cell(rows[idx + 1], "decision")
                    and name_to_seat.get(_cell(rows[idx + 1], "player")) == seat
                ):
                    next_row = rows[idx + 1]
                    c_price = float(_cell(next_row, "product_price"))
                    c_msg = scrub_text_pii(_msg_cell(next_row, "message"), name_replacements=replacements)
                    act_dec["product_price"] = c_price
                    if c_msg and allow_msg:
                        act_dec["message"] = c_msg
                    last_price = c_price
                    msg = c_msg if allow_msg else None
                    idx += 1  # consume combined counteroffer row
                elif msg and allow_msg:
                    act_dec["message"] = msg

                events.append(
                    EmittedEvent(
                        event_seq=seq,
                        t_game_ms=None,
                        stage="main",
                        round=rnd,
                        phase="decision",
                        event_kind="action",
                        actor=seat,
                        channel="public",
                        visible_to=("player_1", "player_2"),
                        action_type="decision",
                        action=act_dec,
                        text=msg if allow_msg else None,
                        move_source=s1.kind if seat == "player_1" else s2.kind,
                        prompt_format=p_fmt if p_txt else None,
                        prompt_rendered=p_txt,
                        raw_model_output=r_txt,
                        annotations=({"stray_message": msg} if (msg and not allow_msg) else None),
                    )
                )
                seq += 1

                is_outside = (
                    dec in ("WalkAway", "SellToJhon", "BuyFromJhon", "SellToJohn", "BuyFromJohn", "DealWithJhon", "DealWithJohn")
                    or "jhon" in dec.lower()
                    or "john" in dec.lower()
                )
                if dec == "AcceptOffer" and last_price is not None:
                    result = {
                        "outcome": "agreement",
                        "agreed_price": last_price,
                        "agreed_round": rnd,
                        "player_1_payoff": round(last_price - s_val, 2),
                        "player_2_payoff": round(b_val - last_price, 2),
                    }
                    settled = True
                elif is_outside:
                    result = {
                        "outcome": "walked_away",
                        "walked_away_by": seat,
                        "player_1_payoff": 0.0,
                        "player_2_payoff": 0.0,
                    }
                    settled = True
            elif msg:
                n_orphan_msg_rows += 1
            idx += 1

        if not settled:
            outcome_lbl = str(
                cfg_raw.get("result_outcome")
                or ("no_deal" if last_rnd >= raw_max_rounds else "incomplete")
            )
            result = {
                "outcome": outcome_lbl,
                "player_1_payoff": 0.0,
                "player_2_payoff": 0.0,
            }

        # Paper negotiation consistency filter (§3 / Appendix llm_data):
        if not is_comp:
            if n_decision_rows > raw_max_rounds:
                extra_exclusions.append("decisions_exceed_max_rounds")
            if n_orphan_msg_rows > 0 or n_offer_rows > n_decision_rows + 1:
                extra_exclusions.append("messages_exceed_decisions")

    elif family == "persuasion":
        price = float(game_args["product_price"])
        v_abs = float(game_args["v"]) * price
        u_abs = float(game_args.get("c", 0.0)) * price
        know_cv = bool(game_args.get("is_seller_know_cv", True))
        is_text = game_args.get("seller_message_type") == "text"
        cur_quality = "low"
        bought_high = bought_low = passed_high = passed_low = 0
        seller_tot = buyer_tot = 0.0

        seller_aliases = {"alice", "player_1", "the seller", "seller"}
        if pub1.lower() not in {"bob", "player_2", "the buyer", "buyer"}:
            seller_aliases.add(pub1.lower())
        buyer_aliases = {"bob", "player_2", "the buyer", "buyer"}
        if pub2.lower() not in {"alice", "player_1", "the seller", "seller"}:
            buyer_aliases.add(pub2.lower())

        for row in rows:
            p_raw = _cell(row, "player")
            p_low = p_raw.lower()
            rnd = int(_cell(row, "round") or 1)
            if p_low == "nature":
                rq = _cell(row, "round_quality").lower()
                cur_quality = "high" if "high" in rq else "low"
                nat_act: dict[str, Any] = {"quality": cur_quality, "product_price": price}
                if know_cv:
                    nat_act["product_worth"] = v_abs if cur_quality == "high" else u_abs
                events.append(
                    EmittedEvent(
                        event_seq=seq,
                        t_game_ms=None,
                        stage="main",
                        round=rnd,
                        phase="nature_draw",
                        event_kind="nature",
                        actor="nature",
                        channel="private_state",
                        visible_to=("player_1",),
                        action_type="draw_quality",
                        action=nat_act,
                        move_source="engine",
                    )
                )
                seq += 1
            else:
                # Map strictly by role so "the buyer" or custom buyer names never fall back to seller!
                if p_low in buyer_aliases:
                    seat = "player_2"
                elif p_low in seller_aliases:
                    seat = "player_1"
                else:
                    seat = "player_2"

                msg = scrub_text_pii(_msg_cell(row, "message"), name_replacements=replacements)
                dec = _cell(row, "decision").lower()
                if seat == "player_1":
                    p_txt, r_txt = _pop_log("player_1")
                    ann_p: dict[str, Any] | None = None
                    if is_text:
                        act_p: dict[str, Any] = {"message": msg or ""}
                        atype = "seller_message"
                    else:
                        act_p = {"decision": dec}
                        atype = "seller_recommendation"
                        if msg:
                            ann_p = {"unstructured_note": msg}
                    events.append(
                        EmittedEvent(
                            event_seq=seq,
                            t_game_ms=None,
                            stage="main",
                            round=rnd,
                            phase="seller_message",
                            event_kind="action",
                            actor="player_1",
                            channel="public",
                            visible_to=("player_1", "player_2"),
                            action_type=atype,
                            action=act_p,
                            text=msg if is_text else None,
                            move_source=s1.kind,
                            prompt_format=p_fmt if p_txt else None,
                            prompt_rendered=p_txt,
                            raw_model_output=r_txt,
                            annotations=ann_p,
                        )
                    )
                    seq += 1
                else:
                    if dec not in ("yes", "no"):
                        # Truncated incomplete row — do not fabricate a buyer pass decision.
                        continue
                    p_txt, r_txt = _pop_log("player_2")
                    bought = dec == "yes"
                    if bought:
                        seller_tot += price
                        buyer_tot += (v_abs if cur_quality == "high" else u_abs) - price
                        if cur_quality == "high":
                            bought_high += 1
                        else:
                            bought_low += 1
                    else:
                        if cur_quality == "high":
                            passed_high += 1
                        else:
                            passed_low += 1
                    events.append(
                        EmittedEvent(
                            event_seq=seq,
                            t_game_ms=None,
                            stage="main",
                            round=rnd,
                            phase="buyer_decision",
                            event_kind="action",
                            actor="player_2",
                            channel="public",
                            visible_to=("player_1", "player_2"),
                            action_type="buyer_decision",
                            action={"decision": dec},
                            move_source=s2.kind,
                            prompt_format=p_fmt if p_txt else None,
                            prompt_rendered=p_txt,
                            raw_model_output=r_txt,
                            annotations=({"stray_message": msg} if msg else None),
                        )
                    )
                    seq += 1

        rounds_played = bought_high + bought_low + passed_high + passed_low
        total_r = int(game_args["total_rounds"])
        result = {
            "outcome": "completed" if rounds_played >= total_r else "incomplete",
            "player_1_payoff": round(seller_tot, 2),
            "player_2_payoff": round(buyer_tot, 2),
            "rounds_played": rounds_played,
            "rounds_bought": bought_high + bought_low,
            "rounds_total": total_r,
            "bought_high": bought_high,
            "bought_low": bought_low,
            "passed_high": passed_high,
            "passed_low": passed_low,
        }

    result["payoffs"] = {
        "player_1": float(result.get("player_1_payoff", 0.0)),
        "player_2": float(result.get("player_2_payoff", 0.0)),
    }

    if family == "bargaining":
        score_bargaining_spe_events(game_args, events, result)
    outcomes = score_outcomes(family, game_args, result)

    out_lbl = str(result.get("outcome", "completed"))
    if out_lbl == "incomplete":
        status = "error"
    elif out_lbl == "no_deal":
        status = "no_deal"
    elif out_lbl == "walked_away":
        status = "walkaway"
    else:
        status = "completed"

    dt_parsed: datetime | None = None
    if cfg_raw.get("date"):
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                dt_parsed = datetime.strptime(str(cfg_raw["date"])[:19], fmt).replace(
                    tzinfo=timezone.utc
                )
                break
            except ValueError:
                continue

    # Always recompute the hash from the game parameters (as the local runner does, framing
    # included) so one configuration maps to one config_hash across every collection; a hash
    # stored in the raw config is not trusted.
    hash_args = dict(game_args)
    if framing != "canonical":
        hash_args["framing"] = framing
    try:
        cfg_hash = compute_config_hash(hash_args, game_family=family)
    except ValueError:
        # Off-grid ablation config (e.g. allow_buyer_message=True): hash raw args without strict family check
        cfg_hash = compute_config_hash(hash_args, game_family=None)
        extra_exclusions.append("off_grid_variant")

    if collection is not None and collection not in COLLECTION_GROUPS and collection != "all":
        resolved_col = collection
    else:
        resolved_col = _infer_collection(game_dir, cfg_raw, s1, s2, dt_parsed)

    resolved_src = source_platform or str(cfg_raw.get("source") or "glee_legacy")
    protocol = "platform" if is_comp else "classic"
    seed_val, meta = _extract_seed_and_meta(game_dir, cfg_raw, raw_game_args, normalized_mr)

    exclusions: list[str] = []
    if status == "error":
        exclusions.append("incomplete_error")
    for ex in extra_exclusions:
        if ex not in exclusions:
            exclusions.append(ex)

    return GameRecord(
        game_id=game_id,
        collection=resolved_col,
        source_platform=resolved_src,
        game_family=family,
        config=game_args,
        config_hash=cfg_hash,
        protocol=protocol,
        interaction_mode="turn_based",
        framing=framing,
        seed=seed_val,
        started_at_utc=dt_parsed,
        completed_at_utc=dt_parsed,
        status=status,
        participants=(s1, s2),
        result=result,
        outcomes=outcomes,
        events=events,
        included_in_main_analysis=(len(exclusions) == 0),
        exclusion_reasons=exclusions,
        opponent_reveal_mode=cfg_raw.get("opponent_reveal_mode"),
        rounds_completed=int(
            result.get("agreed_round")
            or result.get("rounds_played")
            or max((e.round or 0 for e in events), default=0)
        ),
        metadata=meta,
    )


def is_legacy_tree(path: Path) -> bool:
    """Return True if ``path`` looks like a legacy GLEE ``config.json`` + ``game.csv`` directory tree."""
    if not path.is_dir():
        return False
    if (path / "manifest.json").exists() or (path / "data").is_dir() or (path / "stream").is_dir():
        return False
    if (path / "config.json").is_file() and (path / "game.csv").is_file():
        return True
    for sub in ("human_vs_llm", "llm_vs_llm", "bargaining", "negotiation", "persuasion"):
        if (path / sub).is_dir():
            return True
    return any(
        not any(p.startswith(".") for p in cf.relative_to(path).parts)
        for cf in path.rglob("config.json")
    )


def import_legacy_tree(
    source_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    collection: str | None = None,
    allowed_collections: Sequence[str] | None = None,
    source_platform: str | None = None,
    family: str | None = None,
    anonymize_names: bool = True,
    included_game_ids: set[str] | None = None,
    compact: bool = False,
    overwrite: bool = False,
    limit: int | None = None,
) -> GleeDataset:
    """Import a legacy sharded GLEE directory tree into a ``GleeDataset`` bundle."""
    src = Path(source_dir)
    if output_dir is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="glee_legacy_bundle_"))
        bundle = GleeDataset(tmp_dir)
    else:
        bundle = GleeDataset(output_dir)

    allowed_filter = resolve_collections(allowed_collections)
    explicit_col = collection
    if collection is not None and (collection in COLLECTION_GROUPS or collection == "all"):
        allowed_filter = resolve_collections(collection)
        explicit_col = None

    existing_ids = set() if overwrite else bundle.existing_game_ids()
    seen_in_scan: dict[str, Path] = {}

    cfg_files = sorted(src.rglob("config.json"))
    game_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    config_rows_by_hash: dict[str, dict[str, Any]] = {}
    imported = 0

    for cf in cfg_files:
        rel_parts = cf.relative_to(src).parts
        # Skip hidden / unfinished directories such as .partial, .git, .tmp:
        if any(part.startswith(".") for part in rel_parts) or cf.parent.name.startswith("."):
            continue

        gdir = cf.parent
        if not (gdir / "game.csv").is_file():
            continue
        if family is not None and f"/{family}/" not in gdir.as_posix() and gdir.parent.name != family:
            raw_peek = json.loads(cf.read_text(encoding="utf-8"))
            if str(raw_peek.get("game_type", "")).lower() != family.lower():
                continue

        candidate_gid = gdir.name
        if candidate_gid in seen_in_scan and seen_in_scan[candidate_gid] != gdir:
            rel_key = gdir.relative_to(src).as_posix()
            candidate_gid = hashlib.sha256(rel_key.encode()).hexdigest()[:16].upper()
        seen_in_scan[candidate_gid] = gdir

        if candidate_gid in existing_ids:
            continue

        rec = parse_legacy_game_dir(
            gdir,
            game_id=candidate_gid,
            collection=explicit_col,
            source_platform=source_platform,
            anonymize_names=anonymize_names,
        )
        if family is not None and rec.game_family != family.lower():
            continue
        if allowed_filter is not None and rec.collection not in set(allowed_filter):
            continue
        if included_game_ids is not None and rec.game_id not in included_game_ids:
            if "not_in_inclusion_manifest" not in rec.exclusion_reasons:
                rec.exclusion_reasons.append("not_in_inclusion_manifest")
            rec.included_in_main_analysis = False

        game_rows.append(rec.to_game_row())
        event_rows.extend(rec.to_event_rows())
        if rec.config_hash not in config_rows_by_hash and "off_grid_variant" not in rec.exclusion_reasons:
            config_rows_by_hash[rec.config_hash] = build_config_row(
                rec.game_family,
                rec.config,
                num_players=len(rec.participants),
                interaction_mode=rec.interaction_mode,
                framing=rec.framing,
            )
        imported += 1
        if limit is not None and imported >= limit:
            break

    if game_rows or event_rows or config_rows_by_hash:
        bundle.append_raw_rows(
            config_rows=list(config_rows_by_hash.values()),
            game_rows=game_rows,
            event_rows=event_rows,
        )
    if compact:
        bundle.compact()
    return bundle
