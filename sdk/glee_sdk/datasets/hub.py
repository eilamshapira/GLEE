"""Load the released GLEE dataset from the HuggingFace Hub into a ``GleeDataset``.

The Hub release stores each dataset and game family as Parquet tables under
``data/<dataset>/<family>/``:

- ``games.parquet``: one row per game, with the game's full ``config.json`` in
  ``config_json`` and the paper's inclusion flag in ``in_paper_analysis``;
- ``turns.parquet``: the game's moves, one row per ``game.csv`` row, ordered by
  ``row_idx``;
- ``prompts.parquet`` (optional): each player's ``(prompt, response)`` pairs,
  ordered by ``turn_idx``.

Each game is converted with the same parser used for local GLEE game folders,
and the converted bundle is cached on disk per Hub revision, so later loads are
fast and offline.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from glee_sdk.datasets.bundle import GleeDataset, build_config_row
from glee_sdk.datasets.legacy_import import parse_legacy_game
from glee_sdk.datasets.schema import (
    ALL_COLLECTIONS,
    DEFAULT_HF_REPO,
    SCHEMA_VERSION,
    build_arrow_schemas,
    require_pyarrow,
    safe_collection_name,
)


def _require_hub() -> Any:
    try:
        import huggingface_hub
    except ImportError as exc:
        raise ImportError(
            "Loading datasets from HuggingFace Hub requires huggingface_hub. "
            "Install with: pip install 'glee-sdk[data]'"
        ) from exc
    return huggingface_hub


def _require_pandas() -> Any:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "Loading datasets from HuggingFace Hub requires pandas and pyarrow. "
            "Install with: pip install 'glee-sdk[data]'"
        ) from exc
    return pd


def _clean(value: Any) -> Any:
    """Turn pandas missing values into ``None`` and leave everything else as is."""
    if value is None:
        return None
    try:
        if value != value:  # NaN
            return None
    except (TypeError, ValueError):
        pass
    if type(value).__name__ in ("NAType", "NaTType"):
        return None
    return value


def _group_rows(df: Any, order_col: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if df is None or len(df) == 0:
        return out
    df = df.sort_values(["game_id", order_col], kind="stable")
    cols = [c for c in df.columns if c not in ("game_id", order_col)]
    gids = df["game_id"].tolist()
    values = {c: df[c].tolist() for c in cols}
    for i, gid in enumerate(gids):
        out[str(gid)].append({c: _clean(values[c][i]) for c in cols})
    return out


def _group_logs(df: Any) -> dict[str, dict[int, list[tuple[str, str]]]]:
    out: dict[str, dict[int, list[tuple[str, str]]]] = defaultdict(lambda: {1: [], 2: []})
    if df is None or len(df) == 0:
        return out
    df = df.sort_values(["game_id", "player", "turn_idx"], kind="stable")
    for gid, player, prompt, response in zip(
        df["game_id"].tolist(), df["player"].tolist(), df["prompt"].tolist(), df["response"].tolist()
    ):
        seat = int(player)
        if seat in (1, 2):
            out[str(gid)][seat].append((_clean(prompt) or "", _clean(response) or ""))
    return out


def _available_shards(api: Any, repo_id: str, revision: str | None) -> dict[tuple[str, str], set[str]]:
    shards: dict[tuple[str, str], set[str]] = defaultdict(set)
    for path in api.list_repo_files(repo_id, repo_type="dataset", revision=revision):
        parts = path.split("/")
        if len(parts) == 4 and parts[0] == "data" and parts[3].endswith(".parquet"):
            shards[(parts[1], parts[2])].add(parts[3][: -len(".parquet")])
    return shards


def convert_hub_shard(
    games_df: Any,
    turns_df: Any,
    prompts_df: Any | None,
    *,
    collection: str,
    family: str,
    anonymize_names: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Convert one ``(dataset, family)`` shard of the Hub release into bundle rows.

    Returns ``(game_rows, event_rows, config_rows_by_hash)``.
    """
    turns_by_game = _group_rows(turns_df, "row_idx")
    logs_by_game = _group_logs(prompts_df)

    game_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    config_rows: dict[str, dict[str, Any]] = {}

    for gid, cfg_json, in_paper in zip(
        games_df["game_id"].tolist(),
        games_df["config_json"].tolist(),
        games_df["in_paper_analysis"].tolist(),
    ):
        gid = str(gid)
        cfg_raw = json.loads(cfg_json) if isinstance(cfg_json, str) else dict(cfg_json)
        logs = logs_by_game.get(gid, {1: [], 2: []})
        rec = parse_legacy_game(
            cfg_raw,
            turns_by_game.get(gid, []),
            logs[1],
            logs[2],
            game_id=gid,
            path_hint=Path(collection) / family / gid,
            collection=collection,
            source_platform="glee_hub",
            anonymize_names=anonymize_names,
        )
        if rec.game_family != family:
            raise ValueError(
                f"Game {gid} in {collection}/{family} has game_type {rec.game_family!r}"
            )
        # The release's own flag is the paper's inclusion rule; it replaces the parser's guess.
        rec.included_in_main_analysis = bool(in_paper)
        rec.exclusion_reasons = [] if in_paper else ["not_in_paper_analysis"]

        game_rows.append(rec.to_game_row())
        event_rows.extend(rec.to_event_rows())
        if rec.config_hash not in config_rows:
            config_rows[rec.config_hash] = build_config_row(
                rec.game_family,
                rec.config,
                num_players=len(rec.participants),
                interaction_mode=rec.interaction_mode,
                framing=rec.framing,
            )
    return game_rows, event_rows, config_rows


def load_hub_dataset(
    repo_id: str = DEFAULT_HF_REPO,
    *,
    collections: Sequence[str] | None = None,
    family: str | None = None,
    include_prompts: bool = False,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
) -> GleeDataset:
    """Download (once) and convert the Hub release into a cached ``GleeDataset``.

    Args:
        repo_id: HuggingFace dataset repository.
        collections: Dataset names to load (e.g. ``["llm_vs_llm", "human_vs_llm"]``);
            ``None`` loads all of them.
        family: Convert only collections that contain this family (filter the
            family itself when reading, e.g. ``ds.games(family=...)``).
        include_prompts: Also download each player's prompts and responses and attach
            them to the moves. Larger download.
        cache_dir: Where to keep downloads and the converted bundle. Defaults to
            ``$GLEE_CACHE`` or ``~/.cache/glee``.
        revision: Hub branch, tag or commit.
        token: HuggingFace token, for a private repository.
    """
    hub = _require_hub()
    pd = _require_pandas()

    api = hub.HfApi(token=token)
    info = api.dataset_info(repo_id, revision=revision)
    sha = str(info.sha)
    shards = _available_shards(api, repo_id, sha)

    wanted_cols = set(collections) if collections is not None else None
    selected = sorted(
        (ds, fam)
        for (ds, fam), tables in shards.items()
        if "games" in tables
        and "turns" in tables
        and (wanted_cols is None or ds in wanted_cols)
        and (family is None or fam == family)
    )
    if wanted_cols is not None:
        present = {ds for ds, _ in shards}
        unknown = wanted_cols - present - set(ALL_COLLECTIONS)
        if unknown or not (wanted_cols & present):
            raise ValueError(
                f"Unknown collection(s) {sorted(unknown or wanted_cols)}; the release has {sorted(present)}"
            )

    root = Path(cache_dir or os.environ.get("GLEE_CACHE") or Path.home() / ".cache" / "glee")
    suffix = "with_prompts" if include_prompts else "moves"
    bundle_dir = root / "bundles" / SCHEMA_VERSION.replace("/", "_") / repo_id.replace("/", "__") / sha / suffix

    by_collection: dict[str, list[str]] = defaultdict(list)
    for ds, fam in sorted(shards):
        if "games" in shards[(ds, fam)] and "turns" in shards[(ds, fam)]:
            by_collection[ds].append(fam)
    for ds in sorted({ds for ds, _ in selected}):
        if not (bundle_dir / "data" / "games" / f"{safe_collection_name(ds)}.parquet").exists():
            _build_collection(
                hub,
                pd,
                repo_id,
                sha,
                ds,
                by_collection[ds],
                shards,
                bundle_dir=bundle_dir,
                hub_cache=root / "hub",
                include_prompts=include_prompts,
                token=token,
            )

    wanted = tuple(sorted({ds for ds, _ in selected}))
    bundle = GleeDataset(
        bundle_dir,
        hf_repo_id=repo_id,
        hf_revision=sha,
        default_collection=wanted or None,
    )
    return bundle


def _build_collection(
    hub: Any,
    pd: Any,
    repo_id: str,
    sha: str,
    collection: str,
    families: Sequence[str],
    shards: dict[tuple[str, str], set[str]],
    *,
    bundle_dir: Path,
    hub_cache: Path,
    include_prompts: bool,
    token: str | bool | None,
) -> None:
    """Convert every family of one collection and write its Parquet shards atomically."""
    pa = require_pyarrow()
    import pyarrow.parquet as pq

    schemas = build_arrow_schemas()
    games_dir = bundle_dir / "data" / "games"
    events_dir = bundle_dir / "data" / "events"
    games_dir.mkdir(parents=True, exist_ok=True)
    events_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_collection_name(collection)
    tmp_games = games_dir / f".{stem}.parquet.tmp"
    tmp_events = events_dir / f".{stem}.parquet.tmp"

    config_rows: dict[str, dict[str, Any]] = {}
    n_games = n_events = 0
    with pq.ParquetWriter(tmp_games, schemas["games"], compression="zstd") as gw, pq.ParquetWriter(
        tmp_events, schemas["events"], compression="zstd"
    ) as ew:
        for fam in families:
            tables = ["games", "turns"]
            if include_prompts and "prompts" in shards[(collection, fam)]:
                tables.append("prompts")
            frames: dict[str, Any] = {}
            for table in tables:
                path = hub.hf_hub_download(
                    repo_id,
                    f"data/{collection}/{fam}/{table}.parquet",
                    repo_type="dataset",
                    revision=sha,
                    cache_dir=str(hub_cache),
                    token=token,
                )
                frames[table] = pd.read_parquet(path)
            game_rows, event_rows, cfgs = convert_hub_shard(
                frames["games"],
                frames["turns"],
                frames.get("prompts"),
                collection=collection,
                family=fam,
            )
            del frames
            game_rows.sort(key=lambda r: r["game_id"])
            event_rows.sort(key=lambda r: (r["game_id"], int(r["event_seq"])))
            gw.write_table(pa.Table.from_pylist(game_rows, schema=schemas["games"]))
            ew.write_table(pa.Table.from_pylist(event_rows, schema=schemas["events"]))
            n_games += len(game_rows)
            n_events += len(event_rows)
            config_rows.update(cfgs)
            del game_rows, event_rows

    # Merge this collection's configurations into the bundle's shared table:
    cfg_path = bundle_dir / "data" / "configs.parquet"
    if cfg_path.exists():
        for row in pq.read_table(cfg_path).to_pylist():
            config_rows.setdefault(row["config_hash"], row)
    merged = sorted(config_rows.values(), key=lambda r: (r["game_family"], r["config_hash"]))
    tmp_cfg = cfg_path.with_name(".configs.parquet.tmp")
    pq.write_table(pa.Table.from_pylist(merged, schema=schemas["configs"]), tmp_cfg, compression="zstd")

    manifest_path = bundle_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["source"] = {"hf_repo_id": repo_id, "hf_revision": sha}
    manifest.setdefault("collections", {})[stem] = {"games": n_games, "events": n_events}

    # Events and configs land before the games shard, whose presence marks the collection as built.
    os.replace(tmp_events, events_dir / f"{stem}.parquet")
    os.replace(tmp_cfg, cfg_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_games, games_dir / f"{stem}.parquet")


def load_hub_table(
    collection: str,
    family: str,
    table: str,
    *,
    repo_id: str = DEFAULT_HF_REPO,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
) -> Any:
    """Return one table of the Hub release as a pandas ``DataFrame``, unconverted.

    Useful for tables the canonical schema does not cover, such as ``calls``
    (every model call, with reasoning content and token counts, where recorded).
    """
    hub = _require_hub()
    pd = _require_pandas()
    root = Path(cache_dir or os.environ.get("GLEE_CACHE") or Path.home() / ".cache" / "glee")
    path = hub.hf_hub_download(
        repo_id,
        f"data/{collection}/{family}/{table}.parquet",
        repo_type="dataset",
        revision=revision,
        cache_dir=str(root / "hub"),
        token=token,
    )
    return pd.read_parquet(path)
