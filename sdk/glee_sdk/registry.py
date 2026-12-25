"""Extensible game-family registry for ``glee_sdk``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from glee_sdk.engine.base import EventEngine


@dataclass(frozen=True)
class FamilySpec:
    """Registration descriptor binding a game family's engine, grids, and helpers.

    Attributes:
        name: Lowercase family identifier (e.g. ``"bargaining"``).
        engine: ``EventEngine`` class or instance implementing the game rules.
        grids: Mapping from preset name (e.g. ``"paper"``, ``"competition"``) to
            parameter-axis dictionaries.
        config_filter: Optional predicate ``(config, preset) -> bool`` filtering
            cartesian-product configurations for a given preset.
        default_extensions: Default values for optional extension keys. Keys
            matching these defaults are omitted during canonical hashing so
            historical configuration hashes remain immutable.
        roles: Mapping of default seat identifiers to role labels.
        outcome_metrics: Optional ``(config, result) -> dict`` computing
            ``efficiency``, ``fairness``, and ``self_gains``.
        equilibrium_metrics: Optional ``(config, events, result) -> dict``
            computing analytical equilibrium adherence metrics.
        heuristic: Optional ``(state, player) -> action_dict`` baseline policy.
    """

    name: str
    engine: type[EventEngine] | EventEngine
    grids: dict[str, dict[str, tuple[Any, ...]]] = field(default_factory=dict)
    config_filter: Callable[[dict[str, Any], str], bool] | None = None
    default_extensions: dict[str, Any] = field(default_factory=dict)
    pinned_extensions: dict[str, Any] = field(default_factory=dict)
    strict_keys: bool = False
    roles: dict[str, str] = field(
        default_factory=lambda: {"player_1": "alice", "player_2": "bob"}
    )
    outcome_metrics: Callable[..., dict[str, Any]] | None = None
    equilibrium_metrics: Callable[..., dict[str, Any]] | None = None
    heuristic: Callable[[dict[str, Any], str], dict[str, Any]] | None = None

    def allowed_config_keys(self) -> set[str]:
        """Return all recognized parameter keys across grids and extensions."""
        keys: set[str] = set(self.default_extensions.keys()) | set(self.pinned_extensions.keys())
        for grid in self.grids.values():
            keys.update(grid.keys())
        return keys


_REGISTRY: dict[str, FamilySpec] = {}
_BUILTINS_INITIALIZED: bool = False


def _ensure_builtin_families() -> None:
    global _BUILTINS_INITIALIZED
    if not _BUILTINS_INITIALIZED:
        _BUILTINS_INITIALIZED = True
        from glee_sdk.engine import register_builtin_families

        register_builtin_families()


def register_family(spec: FamilySpec, *, replace: bool = True) -> None:
    """Register a game family specification in the SDK registry."""
    _ensure_builtin_families()
    name = spec.name.strip().lower()
    if not name:
        raise ValueError("Family name must be non-empty")
    if not replace and name in _REGISTRY:
        raise ValueError(f"Game family {name!r} is already registered")
    _REGISTRY[name] = spec


def unregister_family(name: str) -> None:
    """Remove a custom family from the registry (primarily for isolated tests)."""
    _ensure_builtin_families()
    _REGISTRY.pop(name.strip().lower(), None)


def get_family(name: str) -> FamilySpec:
    """Look up a registered ``FamilySpec`` by name."""
    _ensure_builtin_families()
    key = name.strip().lower()
    spec = _REGISTRY.get(key)
    if spec is None:
        raise ValueError(
            f"Unknown game family: {name!r}. Registered families: {list(_REGISTRY)}"
        )
    return spec


def get_engine(name: str) -> type[EventEngine] | EventEngine:
    """Return the engine registered for ``name``."""
    return get_family(name).engine


def list_families() -> list[str]:
    """Return all registered game family names in registration order."""
    _ensure_builtin_families()
    return list(_REGISTRY.keys())
