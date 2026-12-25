"""Canonical PyArrow table schemas for ``GLEE-Data 1.0`` Parquet bundles."""

from __future__ import annotations

from typing import Any, Sequence

SCHEMA_VERSION = "glee-data/1.0"
DEFAULT_HF_REPO = "EilamSha/GLEE"

# The datasets of the released GLEE collection, as named on the HuggingFace Hub:
LLM_COLLECTIONS: tuple[str, ...] = (
    "llm_vs_llm",
    "llm_vs_llm_v2",
    "naturalistic_framing",
)
HUMAN_COLLECTIONS: tuple[str, ...] = (
    "human_vs_llm",
    "human_vs_llm_v2",
)
ALL_COLLECTIONS: tuple[str, ...] = LLM_COLLECTIONS + HUMAN_COLLECTIONS

COLLECTION_GROUPS: dict[str, tuple[str, ...]] = {
    "llm": LLM_COLLECTIONS,
    "human": HUMAN_COLLECTIONS,
}


def safe_collection_name(name: str) -> str:
    """Return a filesystem-safe shard stem for a collection identifier."""
    return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(name))


def resolve_collections(
    collection: str | Sequence[str] | None,
) -> tuple[str, ...] | None:
    """Resolve a collection name, group alias (e.g. ``'original'``, ``'new'``, ``'all'``), or list.

    Returns ``None`` when all collections should be included (``collection=None`` or ``'all'``).
    """
    if collection is None:
        return None
    items = [collection] if isinstance(collection, str) else list(collection)
    expanded: list[str] = []
    for item in items:
        key = str(item).strip()
        if not key:
            continue
        if key == "all":
            return None
        if key in COLLECTION_GROUPS:
            for member in COLLECTION_GROUPS[key]:
                if member not in expanded:
                    expanded.append(member)
        elif key not in expanded:
            expanded.append(key)
    return tuple(expanded) if expanded else None


def require_pyarrow() -> Any:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError(
            "Parquet dataset operations require pyarrow. "
            "Install with: pip install 'glee-sdk[data]'"
        ) from exc
    return pa


def build_arrow_schemas() -> dict[str, Any]:
    """Construct and return PyArrow schemas for ``configs``, ``games``, and ``events``."""
    pa = require_pyarrow()

    participant_struct = pa.struct(
        [
            ("seat", pa.string()),
            ("role", pa.string()),
            ("kind", pa.string()),
            ("agent_id", pa.string()),
            ("base_model", pa.string()),
            ("provider", pa.string()),
            ("reasoning_mode", pa.string()),
            ("reasoning_budget", pa.int64()),
            ("reasoning_effort", pa.string()),
            ("is_anchor", pa.bool_()),
            ("participant_hash", pa.string()),
            ("meta_json", pa.string()),
        ]
    )

    outcome_seat_struct = pa.struct(
        [
            ("seat", pa.string()),
            ("payoff_raw", pa.float64()),
            ("self_gain", pa.float64()),
        ]
    )

    attachment_struct = pa.struct(
        [
            ("asset_id", pa.string()),
            ("kind", pa.string()),
            ("mime_type", pa.string()),
            ("sha256", pa.string()),
            ("rel_path", pa.string()),
            ("size_bytes", pa.int64()),
            ("meta_json", pa.string()),
        ]
    )

    configs_schema = pa.schema(
        [
            ("config_hash", pa.string()),
            ("game_family", pa.string()),
            ("preset_tags", pa.list_(pa.string())),
            ("num_players", pa.int32()),
            ("interaction_mode", pa.string()),
            ("horizon_type", pa.string()),
            ("complete_information", pa.bool_()),
            ("framing", pa.string()),
            ("game_args_json", pa.string()),
            ("theory_benchmarks_json", pa.string()),
        ]
    )

    games_schema = pa.schema(
        [
            ("schema_version", pa.string()),
            ("game_id", pa.string()),
            ("collection", pa.string()),
            ("source_platform", pa.string()),
            ("game_family", pa.string()),
            ("config_hash", pa.string()),
            ("protocol", pa.string()),
            ("interaction_mode", pa.string()),
            ("framing", pa.string()),
            ("seed", pa.int64()),
            ("started_at_utc", pa.timestamp("ms", tz="UTC")),
            ("completed_at_utc", pa.timestamp("ms", tz="UTC")),
            ("duration_ms", pa.int64()),
            ("status", pa.string()),
            ("included_in_main_analysis", pa.bool_()),
            ("exclusion_reasons", pa.list_(pa.string())),
            ("has_fallback_moves", pa.bool_()),
            ("opponent_reveal_mode", pa.string()),
            ("num_players", pa.int32()),
            ("participants", pa.list_(participant_struct)),
            ("player_1_id", pa.string()),
            ("player_2_id", pa.string()),
            ("player_1_kind", pa.string()),
            ("player_2_kind", pa.string()),
            ("player_1_payoff", pa.float64()),
            ("player_2_payoff", pa.float64()),
            ("player_1_self_gain", pa.float64()),
            ("player_2_self_gain", pa.float64()),
            ("outcomes_by_seat", pa.list_(outcome_seat_struct)),
            ("terminal_outcome", pa.string()),
            ("stages_completed", pa.int32()),
            ("rounds_completed", pa.int32()),
            ("events_count", pa.int32()),
            ("efficiency", pa.float64()),
            ("fairness", pa.float64()),
            ("total_messages", pa.int32()),
            ("total_words", pa.int32()),
            ("total_reasoning_words", pa.int32()),
            ("total_input_tokens", pa.int64()),
            ("total_output_tokens", pa.int64()),
            ("total_reasoning_tokens", pa.int64()),
            ("total_cost_usd", pa.float64()),
            ("game_args_json", pa.string()),
            ("outcome_detail_json", pa.string()),
            ("meta_json", pa.string()),
        ]
    )

    events_schema = pa.schema(
        [
            ("game_id", pa.string()),
            ("event_seq", pa.int32()),
            ("t_game_ms", pa.int64()),
            ("started_at_ms", pa.int64()),
            ("ended_at_ms", pa.int64()),
            ("latency_ms", pa.int64()),
            ("stage", pa.string()),
            ("round", pa.int32()),
            ("phase", pa.string()),
            ("event_kind", pa.string()),
            ("actor", pa.string()),
            ("channel", pa.string()),
            ("visible_to", pa.list_(pa.string())),
            ("in_reply_to_seq", pa.int32()),
            ("supersedes_seq", pa.int32()),
            ("action_type", pa.string()),
            ("action_json", pa.string()),
            ("text", pa.string()),
            ("attachments", pa.list_(attachment_struct)),
            ("move_source", pa.string()),
            ("prompt_format", pa.string()),
            ("prompt_rendered", pa.string()),
            ("raw_model_output", pa.string()),
            ("reasoning_trace", pa.string()),
            ("input_tokens", pa.int32()),
            ("output_tokens", pa.int32()),
            ("reasoning_tokens", pa.int32()),
            ("cost_usd", pa.float64()),
            ("retry_count", pa.int32()),
            ("spe_reference_json", pa.string()),
            ("annotations_json", pa.string()),
        ]
    )

    return {
        "configs": configs_schema,
        "games": games_schema,
        "events": events_schema,
    }
