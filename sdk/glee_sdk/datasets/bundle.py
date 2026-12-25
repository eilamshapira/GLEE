"""Unified ``GleeDataset`` bundle manager (crash-safe JSONL stream + Zstd Parquet + assets)."""

from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from glee_sdk.metrics.equilibrium import best_quigley_equilibrium, rubinstein_spe_shares
from glee_sdk.configs import canonical_config_dict, compute_config_hash, config_preset_tags
from glee_sdk.datasets.schema import (
    SCHEMA_VERSION,
    build_arrow_schemas,
    require_pyarrow,
    resolve_collections,
    safe_collection_name,
)
from glee_sdk.engine.base import horizon_known
from glee_sdk.metrics.equilibrium import bargaining_regime
from glee_sdk.types import AssetRef, GameRecord


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _parse_iso_dt(val: Any) -> datetime | None:
    if val is None or isinstance(val, datetime):
        return val
    if isinstance(val, str) and val:
        s = val.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    return None


def build_config_row(
    game_family: str,
    config: dict[str, Any],
    *,
    num_players: int = 2,
    interaction_mode: str = "turn_based",
    framing: str = "canonical",
) -> dict[str, Any]:
    """Construct a canonical ``configs`` table row for ``(game_family, config)``."""
    eff_cfg = dict(config)
    if framing != "canonical":
        eff_cfg["framing"] = framing
    cfg_hash = compute_config_hash(eff_cfg, game_family=game_family)
    clean_args = canonical_config_dict(config, game_family=game_family)

    try:
        tags = config_preset_tags(game_family, config)
    except Exception:
        tags = []

    if game_family in ("bargaining", "negotiation"):
        h_type = "finite_known" if horizon_known(config.get("max_rounds", 99)) else "infinite_hidden"
        ci = bool(config.get("complete_information", True))
    elif game_family == "persuasion":
        h_type = "finite_known"
        ci = bool(config.get("is_seller_know_cv", True))
    else:
        h_type = str(config.get("horizon_type", "custom"))
        ci = bool(config.get("complete_information", True))

    theory: dict[str, Any] | None = None
    if game_family == "bargaining":
        reg = bargaining_regime(config)
        theory = {"regime": reg}
        if reg in ("interior", "boundary"):
            shares = rubinstein_spe_shares(float(config["delta_1"]), float(config["delta_2"]))
            if shares is not None:
                theory["spe_alice_share"] = round(shares[0], 6)
                theory["spe_bob_share"] = round(shares[1], 6)
    elif game_family == "persuasion" and config.get("is_myopic") and config.get("is_seller_know_cv"):
        beta_s, sale_s = best_quigley_equilibrium(
            float(config["p"]),
            float(config["v"]),
            float(config.get("c", 0.0)),
        )
        theory = {
            "beta_star": round(beta_s, 6),
            "sale_rate_star": round(sale_s, 6),
        }

    return {
        "config_hash": cfg_hash,
        "game_family": game_family,
        "preset_tags": tags,
        "num_players": int(num_players),
        "interaction_mode": interaction_mode,
        "horizon_type": h_type,
        "complete_information": ci,
        "framing": framing,
        "game_args_json": json.dumps(clean_args, sort_keys=True, separators=(",", ":")),
        "theory_benchmarks_json": (
            json.dumps(theory, sort_keys=True, separators=(",", ":"))
            if theory is not None
            else None
        ),
    }


class GleeDataset:
    """Self-contained GLEE dataset bundle supporting live JSONL streaming and Parquet analytics."""

    def __init__(
        self,
        root: str | Path,
        *,
        hf_repo_id: str | None = None,
        hf_revision: str | None = None,
        default_collection: str | Sequence[str] | None = None,
    ):
        self.root = Path(root)
        self.hf_repo_id = hf_repo_id
        self.hf_revision = hf_revision
        self.default_collection = resolve_collections(default_collection)
        self._lock = threading.Lock()

    @property
    def stream_dir(self) -> Path:
        return self.root / "stream"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    # --- Asset Store -------------------------------------------------------

    def store_asset(
        self,
        data: bytes,
        *,
        kind: str = "binary",
        mime_type: str = "application/octet-stream",
        asset_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetRef:
        """Write ``data`` to the content-addressed ``assets/`` store (deduplicated by SHA-256)."""
        digest = hashlib.sha256(data).hexdigest()
        ext = mimetypes.guess_extension(mime_type) or ".bin"
        safe_kind = "".join(ch for ch in kind.lower() if ch.isalnum() or ch in ("_", "-")) or "blob"
        rel = Path("assets") / safe_kind / digest[:2] / f"{digest}{ext}"
        full = self.root / rel
        with self._lock:
            if not full.exists():
                full.parent.mkdir(parents=True, exist_ok=True)
                tmp = full.with_suffix(full.suffix + ".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, full)
        return AssetRef(
            asset_id=asset_id or f"{safe_kind}_{digest[:12]}",
            kind=safe_kind,
            mime_type=mime_type,
            sha256=digest,
            rel_path=rel.as_posix(),
            size_bytes=len(data),
            metadata=dict(metadata or {}),
        )

    def open_asset(self, ref: AssetRef | dict[str, Any]) -> bytes:
        """Read bytes for ``ref`` from the local bundle or lazily from HuggingFace Hub."""
        asset = AssetRef.from_dict(ref) if isinstance(ref, dict) else ref
        local_path = self.root / asset.rel_path
        if local_path.exists():
            return local_path.read_bytes()

        if self.hf_repo_id:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ImportError(
                    "Downloading remote assets requires huggingface_hub. "
                    "Install with: pip install 'glee-sdk[data]'"
                ) from exc
            downloaded = hf_hub_download(
                repo_id=self.hf_repo_id,
                repo_type="dataset",
                filename=asset.rel_path,
                revision=self.hf_revision,
            )
            return Path(downloaded).read_bytes()

        raise FileNotFoundError(f"Asset not found at {local_path}")

    # --- Crash-Safe Live Streaming -----------------------------------------

    def append_game(self, record: GameRecord) -> None:
        """Atomically append a completed ``GameRecord`` to ``stream/*.jsonl``."""
        game_row = record.to_game_row()
        event_rows = record.to_event_rows()
        config_row = build_config_row(
            record.game_family,
            record.config,
            num_players=len(record.participants),
            interaction_mode=record.interaction_mode,
            framing=record.framing,
        )
        self.append_raw_rows(
            game_rows=[game_row],
            event_rows=event_rows,
            config_rows=[config_row],
        )

    @staticmethod
    def _heal_trailing_line(path: Path) -> None:
        """If ``path`` ended mid-line due to an unclean crash, truncate back to the last ``\\n``."""
        if not path.exists():
            return
        size = path.stat().st_size
        if size == 0:
            return
        with open(path, "rb+") as fh:
            read_len = min(size, 65536)
            fh.seek(size - read_len)
            tail = fh.read(read_len)
            if tail.endswith(b"\n"):
                return
            last_nl = tail.rfind(b"\n")
            new_size = (size - read_len + last_nl + 1) if last_nl != -1 else 0
            fh.truncate(new_size)
            fh.flush()
            os.fsync(fh.fileno())

    def append_raw_rows(
        self,
        *,
        game_rows: Sequence[dict[str, Any]],
        event_rows: Sequence[dict[str, Any]],
        config_rows: Sequence[dict[str, Any]] = (),
    ) -> None:
        """Append pre-serialized canonical rows to the write-ahead JSONL stream.

        Configs and events are fsynced *before* ``games.jsonl`` so that a row in
        ``games.jsonl`` serves as the atomic completion commit marker.
        """
        with self._lock:
            self.stream_dir.mkdir(parents=True, exist_ok=True)
            if config_rows:
                cpath = self.stream_dir / "configs.jsonl"
                self._heal_trailing_line(cpath)
                with open(cpath, "a", encoding="utf-8") as cfh:
                    for crow in config_rows:
                        cfh.write(json.dumps(crow, default=_json_default) + "\n")
                    cfh.flush()
                    os.fsync(cfh.fileno())
            if event_rows:
                epath = self.stream_dir / "events.jsonl"
                self._heal_trailing_line(epath)
                with open(epath, "a", encoding="utf-8") as efh:
                    for erow in event_rows:
                        efh.write(json.dumps(erow, default=_json_default) + "\n")
                    efh.flush()
                    os.fsync(efh.fileno())
            if game_rows:
                gpath = self.stream_dir / "games.jsonl"
                self._heal_trailing_line(gpath)
                with open(gpath, "a", encoding="utf-8") as gfh:
                    for grow in game_rows:
                        gfh.write(json.dumps(grow, default=_json_default) + "\n")
                    gfh.flush()
                    os.fsync(gfh.fileno())

    # --- Reading (Parquet + Live Stream Tail) ------------------------------

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with open(path, encoding="utf-8", errors="replace") as fh:
            raw_lines = fh.readlines()
        total = len(raw_lines)
        for idx, raw_line in enumerate(raw_lines):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logging.getLogger("glee_sdk.datasets").warning(
                    "Skipping corrupted/truncated JSONL record at %s line %d/%d",
                    path,
                    idx + 1,
                    total,
                )
        return rows

    def _effective_collections(
        self,
        collection: str | Sequence[str] | None,
    ) -> tuple[str, ...] | None:
        if collection is not None:
            return resolve_collections(collection)
        return self.default_collection

    def _parquet_files(
        self,
        path: Path,
        *,
        shard_collections: tuple[str, ...] | None = None,
    ) -> list[Path]:
        if not path.exists():
            return []
        if path.is_file():
            return [path]
        if shard_collections is not None:
            wanted = {f"{safe_collection_name(c)}.parquet" for c in shard_collections}
            return sorted(f for f in path.glob("*.parquet") if f.name in wanted)
        return sorted(path.glob("*.parquet"))

    def _read_parquet_table(
        self,
        path: Path,
        *,
        shard_collections: tuple[str, ...] | None = None,
        columns: Sequence[str] | None = None,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> Any | None:
        files = self._parquet_files(path, shard_collections=shard_collections)
        if not files:
            return None
        pa = require_pyarrow()
        import pyarrow.parquet as pq

        col_list = list(columns) if columns is not None else None
        flt = filters if filters else None
        tables = [
            pq.read_table(f, columns=col_list, filters=flt, memory_map=True)
            for f in files
        ]
        return pa.concat_tables(tables) if len(tables) > 1 else tables[0]

    def _read_parquet_dir_or_file(
        self,
        path: Path,
        *,
        shard_collections: tuple[str, ...] | None = None,
        columns: Sequence[str] | None = None,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        tbl = self._read_parquet_table(
            path,
            shard_collections=shard_collections,
            columns=columns,
            filters=filters,
        )
        return tbl.to_pylist() if tbl is not None else []

    def collections(self) -> list[str]:
        """List all collection names present in this bundle (respecting any active filter)."""
        cols: set[str] = set()
        if self.manifest_path.exists():
            try:
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                cols.update(str(k) for k in (manifest.get("collections") or {}).keys())
            except Exception:
                pass
        games_pq = self.data_dir / "games"
        if games_pq.exists():
            cols.update(f.stem for f in games_pq.glob("*.parquet"))
        for r in self._read_jsonl(self.stream_dir / "games.jsonl"):
            cols.add(str(r.get("collection") or "default"))
        if self.default_collection is not None:
            allowed = {safe_collection_name(c) for c in self.default_collection} | set(
                self.default_collection
            )
            cols = {c for c in cols if c in allowed}
        return sorted(cols)

    def existing_game_ids(self) -> set[str]:
        """Return all ``game_id``s already recorded in either Parquet or JSONL stream."""
        ids: set[str] = set()
        for r in self._read_jsonl(self.stream_dir / "games.jsonl"):
            ids.add(str(r["game_id"]))
        games_pq = self.data_dir / "games"
        if games_pq.exists():
            require_pyarrow()
            import pyarrow.parquet as pq

            for f in games_pq.glob("*.parquet"):
                tbl = pq.read_table(f, columns=["game_id"], memory_map=True)
                ids.update(str(x) for x in tbl.column("game_id").to_pylist())
        return ids

    def config_rows(
        self,
        *,
        family: str | None = None,
        preset: str | None = None,
    ) -> list[dict[str, Any]]:
        """Load deduplicated canonical configuration rows."""
        filters: list[tuple[str, str, Any]] = []
        if family is not None:
            filters.append(("game_family", "==", family))
        by_hash: dict[str, dict[str, Any]] = {}
        for row in self._read_parquet_dir_or_file(
            self.data_dir / "configs.parquet",
            filters=filters or None,
        ):
            by_hash[row["config_hash"]] = row
        for row in self._read_jsonl(self.stream_dir / "configs.jsonl"):
            by_hash[row["config_hash"]] = row

        out = list(by_hash.values())
        if family is not None:
            out = [r for r in out if r["game_family"] == family]
        if preset is not None:
            out = [r for r in out if preset in (r.get("preset_tags") or [])]
        return out

    def _game_filters(
        self,
        *,
        family: str | Sequence[str] | None = None,
        included_only: bool = False,
    ) -> list[tuple[str, str, Any]]:
        filters: list[tuple[str, str, Any]] = []
        if family is not None:
            if isinstance(family, str):
                filters.append(("game_family", "==", family))
            else:
                filters.append(("game_family", "in", list(family)))
        if included_only:
            filters.append(("included_in_main_analysis", "==", True))
        return filters

    def game_rows(
        self,
        *,
        collection: str | Sequence[str] | None = None,
        family: str | Sequence[str] | None = None,
        included_only: bool = False,
        columns: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Load canonical game summary rows across Parquet shards and any live stream tail."""
        eff_cols = self._effective_collections(collection)
        pq_filters = self._game_filters(family=family, included_only=included_only)
        req_cols = list(columns) if columns is not None else None
        read_cols = req_cols
        if req_cols is not None:
            needed = set(req_cols) | {"game_id", "collection", "game_family", "included_in_main_analysis"}
            read_cols = sorted(needed)

        by_id: dict[str, dict[str, Any]] = {}
        for row in self._read_parquet_dir_or_file(
            self.data_dir / "games",
            shard_collections=eff_cols,
            columns=read_cols,
            filters=pq_filters or None,
        ):
            by_id[row["game_id"]] = row
        for row in self._read_jsonl(self.stream_dir / "games.jsonl"):
            row = dict(row)
            row["started_at_utc"] = _parse_iso_dt(row.get("started_at_utc"))
            row["completed_at_utc"] = _parse_iso_dt(row.get("completed_at_utc"))
            by_id[row["game_id"]] = row

        rows = list(by_id.values())
        if eff_cols is not None:
            cols_set = set(eff_cols) | {safe_collection_name(c) for c in eff_cols}
            rows = [r for r in rows if str(r.get("collection") or "default") in cols_set]
        if family is not None:
            fams = {family} if isinstance(family, str) else set(family)
            rows = [r for r in rows if r.get("game_family") in fams]
        if included_only:
            rows = [r for r in rows if r.get("included_in_main_analysis")]
        if req_cols is not None:
            rows = [{k: r.get(k) for k in req_cols} for r in rows]
        return rows

    def _resolve_event_columns(
        self,
        columns: Sequence[str] | None,
        include_prompts: bool,
    ) -> list[str] | None:
        if columns is not None:
            return list(columns)
        if not include_prompts:
            heavy = {"prompt_rendered", "raw_model_output", "reasoning_trace"}
            return [f.name for f in build_arrow_schemas()["events"] if f.name not in heavy]
        return None

    def event_rows(
        self,
        *,
        game_ids: set[str] | Sequence[str] | None = None,
        collection: str | Sequence[str] | None = None,
        family: str | Sequence[str] | None = None,
        include_invalid: bool = True,
        include_prompts: bool = True,
        columns: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Load canonical timeline event rows ordered by ``(game_id, event_seq)``."""
        eff_cols = self._effective_collections(collection)
        target_gids: set[str] | None = set(game_ids) if game_ids is not None else None
        if family is not None or (eff_cols is not None and (self.stream_dir / "events.jsonl").exists()):
            matched_games = self.game_rows(
                collection=eff_cols if eff_cols is not None else "all",
                family=family,
                columns=["game_id"],
            )
            matched_ids = {r["game_id"] for r in matched_games}
            target_gids = matched_ids if target_gids is None else (target_gids & matched_ids)
            if not target_gids:
                return []

        pq_filters: list[tuple[str, str, Any]] = []
        if target_gids is not None and len(target_gids) <= 5000:
            if len(target_gids) == 1:
                pq_filters.append(("game_id", "==", next(iter(target_gids))))
            else:
                pq_filters.append(("game_id", "in", list(target_gids)))
        if not include_invalid:
            pq_filters.append(("event_kind", "!=", "invalid_attempt"))

        req_cols = self._resolve_event_columns(columns, include_prompts)
        read_cols = req_cols
        if req_cols is not None:
            read_cols = sorted(set(req_cols) | {"game_id", "event_seq", "event_kind"})

        by_key: dict[tuple[str, int], dict[str, Any]] = {}
        for row in self._read_parquet_dir_or_file(
            self.data_dir / "events",
            shard_collections=eff_cols,
            columns=read_cols,
            filters=pq_filters or None,
        ):
            gid = row["game_id"]
            if target_gids is not None and gid not in target_gids:
                continue
            by_key[(gid, int(row["event_seq"]))] = row

        committed_stream_gids: set[str] | None = None
        if (self.stream_dir / "events.jsonl").exists() and target_gids is None:
            committed_stream_gids = self.existing_game_ids()

        for row in self._read_jsonl(self.stream_dir / "events.jsonl"):
            gid = row["game_id"]
            if target_gids is not None and gid not in target_gids:
                continue
            if committed_stream_gids is not None and gid not in committed_stream_gids:
                continue
            by_key[(gid, int(row["event_seq"]))] = row

        rows = list(by_key.values())
        if not include_invalid:
            rows = [r for r in rows if r.get("event_kind") != "invalid_attempt"]
        rows.sort(key=lambda r: (r["game_id"], int(r["event_seq"])))
        if req_cols is not None:
            rows = [{k: r.get(k) for k in req_cols} for r in rows]
        return rows

    def iter_events(
        self,
        *,
        collection: str | Sequence[str] | None = None,
        include_prompts: bool = False,
        columns: Sequence[str] | None = None,
        batch_size: int = 10_000,
    ) -> Iterator[dict[str, Any]]:
        """Stream events in bounded memory via PyArrow record batches (+ any JSONL stream tail)."""
        eff_cols = self._effective_collections(collection)
        req_cols = self._resolve_event_columns(columns, include_prompts)
        files = self._parquet_files(self.data_dir / "events", shard_collections=eff_cols)
        if files:
            require_pyarrow()
            import pyarrow.parquet as pq

            for f in files:
                pf = pq.ParquetFile(f, memory_map=True)
                for batch in pf.iter_batches(batch_size=batch_size, columns=req_cols):
                    yield from batch.to_pylist()
        for row in self._read_jsonl(self.stream_dir / "events.jsonl"):
            if req_cols is not None:
                yield {k: row.get(k) for k in req_cols}
            else:
                yield row

    # --- DataFrame Convenience Wrappers (Direct Arrow -> Pandas Fast Path) -

    def configs(self, **kwargs: Any) -> Any:
        """Return ``config_rows(**kwargs)`` as a ``pandas.DataFrame`` if pandas is installed."""
        rows = self.config_rows(**kwargs)
        try:
            import pandas as pd

            return pd.DataFrame(rows)
        except ImportError:
            return rows

    def games(
        self,
        *,
        collection: str | Sequence[str] | None = None,
        family: str | Sequence[str] | None = None,
        included_only: bool = False,
        columns: Sequence[str] | None = None,
    ) -> Any:
        """Return games as a ``pandas.DataFrame`` via zero-dict Arrow conversion when compacted."""
        try:
            import pandas as pd
        except ImportError:
            return self.game_rows(
                collection=collection,
                family=family,
                included_only=included_only,
                columns=columns,
            )

        if not (self.stream_dir / "games.jsonl").exists():
            eff_cols = self._effective_collections(collection)
            pq_filters = self._game_filters(family=family, included_only=included_only)
            tbl = self._read_parquet_table(
                self.data_dir / "games",
                shard_collections=eff_cols,
                columns=columns,
                filters=pq_filters or None,
            )
            return tbl.to_pandas() if tbl is not None else pd.DataFrame()

        return pd.DataFrame(
            self.game_rows(
                collection=collection,
                family=family,
                included_only=included_only,
                columns=columns,
            )
        )

    def events(
        self,
        *,
        game_ids: set[str] | Sequence[str] | None = None,
        collection: str | Sequence[str] | None = None,
        family: str | Sequence[str] | None = None,
        include_invalid: bool = True,
        include_prompts: bool = True,
        columns: Sequence[str] | None = None,
    ) -> Any:
        """Return events as a ``pandas.DataFrame`` via zero-dict Arrow conversion when compacted."""
        try:
            import pandas as pd
        except ImportError:
            return self.event_rows(
                game_ids=game_ids,
                collection=collection,
                family=family,
                include_invalid=include_invalid,
                include_prompts=include_prompts,
                columns=columns,
            )

        if (
            not (self.stream_dir / "events.jsonl").exists()
            and family is None
            and (game_ids is None or len(game_ids) <= 5000)
        ):
            eff_cols = self._effective_collections(collection)
            pq_filters: list[tuple[str, str, Any]] = []
            if game_ids is not None:
                gids = list(game_ids)
                if not gids:
                    return pd.DataFrame()
                pq_filters.append(
                    ("game_id", "==", gids[0]) if len(gids) == 1 else ("game_id", "in", gids)
                )
            if not include_invalid:
                pq_filters.append(("event_kind", "!=", "invalid_attempt"))
            req_cols = self._resolve_event_columns(columns, include_prompts)
            tbl = self._read_parquet_table(
                self.data_dir / "events",
                shard_collections=eff_cols,
                columns=req_cols,
                filters=pq_filters or None,
            )
            return tbl.to_pandas() if tbl is not None else pd.DataFrame()

        return pd.DataFrame(
            self.event_rows(
                game_ids=game_ids,
                collection=collection,
                family=family,
                include_invalid=include_invalid,
                include_prompts=include_prompts,
                columns=columns,
            )
        )

    def reconstruct_view(
        self,
        game_id: str,
        viewer: str,
        *,
        up_to_seq: int | None = None,
        up_to_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        """Reconstruct the exact leak-free event sequence visible to ``viewer``."""
        evs = self.event_rows(game_ids={game_id}, include_invalid=False)
        out: list[dict[str, Any]] = []
        for ev in evs:
            if up_to_seq is not None and int(ev["event_seq"]) > up_to_seq:
                continue
            if (
                up_to_ms is not None
                and ev.get("t_game_ms") is not None
                and int(ev["t_game_ms"]) > up_to_ms
            ):
                continue
            if viewer in (ev.get("visible_to") or []):
                out.append(ev)
        return out

    # --- Compaction to Parquet & Manifest ----------------------------------

    def compact(self) -> dict[str, Any]:
        """Compact all records into Zstd-compressed Parquet shards and write ``manifest.json``."""
        pa = require_pyarrow()
        import pyarrow.parquet as pq

        schemas = build_arrow_schemas()
        with self._lock:
            cfg_rows = self.config_rows()
            g_rows = self.game_rows(collection="all")
            e_rows = self.event_rows(collection="all", include_invalid=True)

            self.data_dir.mkdir(parents=True, exist_ok=True)
            (self.data_dir / "games").mkdir(parents=True, exist_ok=True)
            (self.data_dir / "events").mkdir(parents=True, exist_ok=True)

            # Backfill configs from game_rows if any were missing:
            known_cfgs = {c["config_hash"] for c in cfg_rows}
            for gr in g_rows:
                if gr["config_hash"] not in known_cfgs:
                    args = json.loads(gr["game_args_json"]) if isinstance(gr["game_args_json"], str) else gr["game_args_json"]
                    crow = build_config_row(
                        gr["game_family"],
                        args,
                        num_players=int(gr.get("num_players", 2)),
                        interaction_mode=str(gr.get("interaction_mode", "turn_based")),
                        framing=str(gr.get("framing", "canonical")),
                    )
                    cfg_rows.append(crow)
                    known_cfgs.add(crow["config_hash"])

            cfg_rows.sort(key=lambda r: (r["game_family"], r["config_hash"]))
            cfg_tbl = pa.Table.from_pylist(cfg_rows, schema=schemas["configs"])
            cfg_path = self.data_dir / "configs.parquet"
            pq.write_table(cfg_tbl, cfg_path, compression="zstd")

            # Partition games and events by collection for efficient selective downloads:
            by_col_games: dict[str, list[dict[str, Any]]] = {}
            game_to_col: dict[str, str] = {}
            for gr in g_rows:
                col_name = str(gr.get("collection") or "default")
                safe_col = safe_collection_name(col_name)
                by_col_games.setdefault(safe_col, []).append(gr)
                game_to_col[gr["game_id"]] = safe_col

            by_col_events: dict[str, list[dict[str, Any]]] = {c: [] for c in by_col_games}
            for er in e_rows:
                if er["game_id"] not in game_to_col:
                    continue
                col_key = game_to_col[er["game_id"]]
                by_col_events.setdefault(col_key, []).append(er)

            # Clear old Parquet shards before writing fresh compacted shards:
            for old in (self.data_dir / "games").glob("*.parquet"):
                old.unlink()
            for old in (self.data_dir / "events").glob("*.parquet"):
                old.unlink()

            checksums: dict[str, str] = {
                "data/configs.parquet": hashlib.sha256(cfg_path.read_bytes()).hexdigest()
            }

            for col_key, col_g_rows in sorted(by_col_games.items()):
                col_g_rows.sort(key=lambda r: r["game_id"])
                gtbl = pa.Table.from_pylist(col_g_rows, schema=schemas["games"])
                gpath = self.data_dir / "games" / f"{col_key}.parquet"
                pq.write_table(gtbl, gpath, compression="zstd")
                checksums[f"data/games/{col_key}.parquet"] = hashlib.sha256(gpath.read_bytes()).hexdigest()

                col_e_rows = by_col_events.get(col_key, [])
                col_e_rows.sort(key=lambda r: (r["game_id"], int(r["event_seq"])))
                etbl = pa.Table.from_pylist(col_e_rows, schema=schemas["events"])
                epath = self.data_dir / "events" / f"{col_key}.parquet"
                pq.write_table(etbl, epath, compression="zstd")
                checksums[f"data/events/{col_key}.parquet"] = hashlib.sha256(epath.read_bytes()).hexdigest()

            # Remove stream JSONL files now safely persisted in Parquet:
            for sname in ("configs.jsonl", "games.jsonl", "events.jsonl"):
                spath = self.stream_dir / sname
                if spath.exists():
                    spath.unlink()
            if self.stream_dir.exists() and not any(self.stream_dir.iterdir()):
                self.stream_dir.rmdir()

            manifest = {
                "schema_version": SCHEMA_VERSION,
                "compacted_at_utc": datetime.now(timezone.utc).isoformat(),
                "collections": {
                    col_key: {
                        "games": len(by_col_games[col_key]),
                        "events": len(by_col_events.get(col_key, [])),
                    }
                    for col_key in sorted(by_col_games)
                },
                "totals": {
                    "configs": len(cfg_rows),
                    "games": len(g_rows),
                    "events": len(e_rows),
                },
                "checksums_sha256": checksums,
            }
            self.manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return manifest

    def save_bundle(self, target_dir: str | Path) -> GleeDataset:
        """Copy/export this dataset into a compacted bundle at ``target_dir``."""
        target = GleeDataset(target_dir)
        target.append_raw_rows(
            config_rows=self.config_rows(),
            game_rows=self.game_rows(),
            event_rows=self.event_rows(include_invalid=True),
        )
        target.compact()
        return target
