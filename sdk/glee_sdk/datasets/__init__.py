"""Dataset storage, legacy import, and HuggingFace Hub loading for ``glee_sdk``."""

from glee_sdk.datasets.bundle import GleeDataset, build_config_row
from glee_sdk.datasets.legacy_import import (
    import_legacy_tree,
    is_legacy_tree,
    parse_legacy_game_dir,
    scrub_text_pii,
)
from glee_sdk.datasets.hub import load_hub_table
from glee_sdk.datasets.loader import load_dataset
from glee_sdk.datasets.schema import (
    COLLECTION_GROUPS,
    DEFAULT_HF_REPO,
    ALL_COLLECTIONS,
    HUMAN_COLLECTIONS,
    LLM_COLLECTIONS,
    SCHEMA_VERSION,
    build_arrow_schemas,
    resolve_collections,
)

__all__ = [
    "COLLECTION_GROUPS",
    "DEFAULT_HF_REPO",
    "GleeDataset",
    "ALL_COLLECTIONS",
    "HUMAN_COLLECTIONS",
    "LLM_COLLECTIONS",
    "SCHEMA_VERSION",
    "build_arrow_schemas",
    "build_config_row",
    "import_legacy_tree",
    "is_legacy_tree",
    "load_dataset",
    "load_hub_table",
    "parse_legacy_game_dir",
    "resolve_collections",
    "scrub_text_pii",
]
