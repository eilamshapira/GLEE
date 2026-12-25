"""Unified ``load_dataset`` entrypoint for HuggingFace Hub, local bundles, and legacy trees."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from glee_sdk.datasets.bundle import GleeDataset
from glee_sdk.datasets.legacy_import import import_legacy_tree, is_legacy_tree
from glee_sdk.datasets.schema import (
    COLLECTION_GROUPS,
    DEFAULT_HF_REPO,
    resolve_collections,
)


def load_dataset(
    source: str | Path = DEFAULT_HF_REPO,
    *,
    collection: str | Sequence[str] | None = None,
    family: str | None = None,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
    anonymize_legacy: bool = True,
    limit: int | None = None,
    include_prompts: bool = False,
    token: str | bool | None = None,
) -> GleeDataset:
    """Load a ``GleeDataset`` from a local bundle directory, legacy GLEE tree, or HuggingFace Hub.

    Args:
        source: Either a local filesystem path (GLEE bundle directory or legacy
            ``config.json`` + ``game.csv`` folder tree) or a HuggingFace dataset
            repository ID (default: the released GLEE dataset).
        collection: Optional dataset name (``"llm_vs_llm"``, ``"llm_vs_llm_v2"``,
            ``"naturalistic_framing"``, ``"human_vs_llm"``, ``"human_vs_llm_v2"``),
            group alias (``"llm"``, ``"human"``, ``"all"``), or sequence of names.
            On the Hub, only the matching tables are downloaded.
        family: Optional game-family filter for what is downloaded or imported.
        cache_dir: Optional local cache path for HuggingFace Hub downloads.
        revision: Optional Git branch, tag, or commit hash on HuggingFace Hub.
        anonymize_legacy: Scrub participant names/emails/phones when importing a legacy tree.
        limit: Optional game cap when importing a legacy directory tree.
        include_prompts: On the Hub, also attach each player's prompts and responses.
        token: HuggingFace token, for a private repository.
    """
    target_cols = resolve_collections(collection)
    path_candidate = Path(source)
    if isinstance(source, Path) or path_candidate.exists():
        if is_legacy_tree(path_candidate):
            is_group_or_seq = not isinstance(collection, str) or collection in COLLECTION_GROUPS or collection == "all"
            explicit_tag = None if is_group_or_seq else collection
            ds = import_legacy_tree(
                path_candidate,
                collection=explicit_tag,
                allowed_collections=target_cols if is_group_or_seq else None,
                family=family,
                anonymize_names=anonymize_legacy,
                limit=limit,
            )
            ds.default_collection = target_cols
            return ds
        return GleeDataset(path_candidate, default_collection=target_cols)

    # Otherwise interpret `source` as a HuggingFace Hub dataset repo ID:
    from glee_sdk.datasets.hub import load_hub_dataset

    repo_id = str(source).removeprefix("hf://datasets/").removeprefix("hf://")
    return load_hub_dataset(
        repo_id,
        collections=target_cols,
        family=family,
        include_prompts=include_prompts,
        cache_dir=cache_dir,
        revision=revision,
        token=token,
    )
