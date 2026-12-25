"""Configuration grids, presets, and canonical configuration hashing for GLEE."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from typing import Any

from glee_sdk.registry import get_family, list_families

#: Money scale M shared across all built-in families (paper: 10^2, 10^4, 10^6).
MONEY_SCALES: tuple[int, ...] = (100, 10_000, 1_000_000)

#: Sentinel encoding T=infinity in configuration dictionaries.
INFINITE_HORIZON: int = 99

#: Bargaining discount factors delta_A, delta_B.
DISCOUNT_FACTORS: tuple[float, ...] = (0.8, 0.9, 0.95, 1.0)

#: Negotiation valuation multipliers F_A, F_B (multipliers of M).
VALUATION_FACTORS: tuple[float, ...] = (0.8, 1.0, 1.2, 1.5)

#: Float rounding precision for deterministic cross-platform hashing.
_FLOAT_PRECISION = 6

# --- Parameter grids -------------------------------------------------------

BARGAINING_GRID: dict[str, tuple[Any, ...]] = {
    "delta_1": DISCOUNT_FACTORS,
    "delta_2": DISCOUNT_FACTORS,
    "money_to_divide": MONEY_SCALES,
    "max_rounds": (12, INFINITE_HORIZON),
    "complete_information": (True, False),
    "messages_allowed": (True, False),
}  # 4 * 4 * 3 * 2 * 2 * 2 = 384

NEGOTIATION_GRID: dict[str, tuple[Any, ...]] = {
    "seller_value": VALUATION_FACTORS,
    "buyer_value": VALUATION_FACTORS,
    "product_price_order": MONEY_SCALES,
    "max_rounds": (1, 10, INFINITE_HORIZON),
    "complete_information": (True, False),
    "messages_allowed": (True, False),
}  # 4 * 4 * 3 * 3 * 2 * 2 = 576 (396 under competition filter)

PERSUASION_PAPER_GRID: dict[str, tuple[Any, ...]] = {
    "p": (1 / 3, 0.5, 0.8),
    "v": (1.2, 1.25, 2.0, 3.0, 4.0),
    "c": (0.0,),
    "product_price": MONEY_SCALES,
    "total_rounds": (20,),
    "is_seller_know_cv": (True, False),
    "seller_message_type": ("text", "binary"),
    "is_myopic": (False, True),
}  # 3 * 5 * 1 * 3 * 1 * 2 * 2 * 2 = 360

PERSUASION_GRID: dict[str, tuple[Any, ...]] = {
    **PERSUASION_PAPER_GRID,
    "is_myopic": (False,),
}  # 180 on the competition platform

#: Global extension defaults stripped prior to hashing when unchanged.
GLOBAL_DEFAULT_EXTENSIONS: dict[str, Any] = {
    "framing": "canonical",
    "interaction_mode": "turn_based",
    "num_players": 2,
}

#: Runtime execution metadata keys that never belong in the economic config hash.
RUNTIME_METADATA_KEYS: frozenset[str] = frozenset({"protocol"})


def canonicalize_value(value: Any) -> Any:
    """Normalize numeric types and precision so equal configs serialize identically."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        rounded = round(value, _FLOAT_PRECISION)
        return int(rounded) if rounded == int(rounded) else rounded
    if isinstance(value, dict):
        return {str(k): canonicalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(v) for v in value]
    return value


def canonical_config_dict(
    config: dict[str, Any],
    game_family: str | None = None,
) -> dict[str, Any]:
    """Return the canonical parameter dict with runtime keys and default extensions stripped."""
    defaults = dict(GLOBAL_DEFAULT_EXTENSIONS)
    pinned: dict[str, Any] = {}
    strict_allowed: set[str] | None = None

    if game_family is not None:
        try:
            spec = get_family(game_family)
            defaults.update(spec.default_extensions)
            pinned.update(spec.pinned_extensions)
            if spec.strict_keys:
                strict_allowed = (
                    spec.allowed_config_keys()
                    | set(GLOBAL_DEFAULT_EXTENSIONS.keys())
                    | set(RUNTIME_METADATA_KEYS)
                )
        except ValueError:
            pass
    else:
        defaults.setdefault("is_buyer_know_p", True)
        pinned.setdefault("allow_buyer_message", False)

    cleaned: dict[str, Any] = {}
    for k, v in config.items():
        ks = str(k)
        if ks.startswith("_") or ks in RUNTIME_METADATA_KEYS:
            continue
        if strict_allowed is not None and ks not in strict_allowed:
            raise ValueError(
                f"Unsupported configuration parameter {ks!r} for family {game_family!r}. "
                f"Allowed keys: {sorted(strict_allowed)}"
            )
        if ks in pinned:
            if canonicalize_value(v) != canonicalize_value(pinned[ks]):
                raise ValueError(
                    f"Parameter {ks}={v!r} is not supported for family {game_family or 'persuasion'!r} "
                    f"(must remain {pinned[ks]!r})."
                )
            continue
        if ks in defaults and canonicalize_value(v) == canonicalize_value(defaults[ks]):
            continue
        cleaned[ks] = canonicalize_value(v)
    return cleaned


def compute_config_hash(
    config: dict[str, Any],
    game_family: str | None = None,
) -> str:
    """Return a deterministic 16-char SHA-256 hex digest for ``config``.

    Matches ``backend/app/scoring/config_hash.py`` bit-for-bit across all 960
    competition configurations and all 1,320 paper configurations, while stripping
    internal ``_*`` runtime keys, ``protocol``, and unchanged default extensions.
    """
    cleaned = canonical_config_dict(config, game_family=game_family)
    canonical_json = json.dumps(cleaned, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode()).hexdigest()[:16]


def expand_grid(grid: dict[str, tuple[Any, ...]]) -> list[dict[str, Any]]:
    """Expand a parameter-axis dictionary into its full Cartesian product."""
    keys = list(grid.keys())
    if not keys:
        return []
    return [
        dict(zip(keys, values))
        for values in itertools.product(*(grid[k] for k in keys))
    ]


def negotiation_is_competition_playable(config: dict[str, Any]) -> bool:
    """Competition filter omitting complete-information zero-surplus cells."""
    return not (
        config["seller_value"] >= config["buyer_value"]
        and config["complete_information"]
    )


def all_configs(
    game_family: str,
    preset: str = "competition",
) -> list[dict[str, Any]]:
    """Return configurations for ``game_family`` under ``preset``.

    Built-in presets:
        - ``"competition"`` (default): 384 bargaining, 396 negotiation, 180 persuasion.
        - ``"paper"``: full 1,320-configuration grid of the GLEE paper (384 + 576 + 360).
    """
    spec = get_family(game_family)
    preset_key = preset.strip().lower()

    if preset_key not in spec.grids:
        raise ValueError(
            f"Unknown preset {preset!r} for family {spec.name!r}. "
            f"Available grid presets: {list(spec.grids)}"
        )

    configs = expand_grid(spec.grids[preset_key])
    if spec.config_filter is not None:
        configs = [c for c in configs if spec.config_filter(c, preset_key)]
    return [dict(c) for c in configs]


def get_random_config(
    game_family: str,
    *,
    preset: str = "competition",
    rng: random.Random | Any = random,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Draw a configuration uniformly from ``game_family``'s ``preset`` pool.

    Returns ``(displayed_config, true_config)``.
    """
    pool = all_configs(game_family, preset=preset)
    true_config = dict(rng.choice(pool))
    displayed_config = dict(true_config)
    return displayed_config, true_config


def config_preset_tags(game_family: str, config: dict[str, Any]) -> list[str]:
    """Return all standard preset names to which ``config`` belongs."""
    h = compute_config_hash(config, game_family=game_family)
    spec = get_family(game_family)
    candidates = list(spec.grids.keys())

    tags: list[str] = []
    for preset_name in candidates:
        member_hashes = {
            compute_config_hash(c, game_family=spec.name)
            for c in all_configs(spec.name, preset=preset_name)
        }
        if h in member_hashes:
            tags.append(preset_name)
    return tags


def all_families_configs(preset: str = "paper") -> dict[str, list[dict[str, Any]]]:
    """Return configurations across every registered family supporting ``preset``."""
    out: dict[str, list[dict[str, Any]]] = {}
    for fam in list_families():
        spec = get_family(fam)
        if preset in spec.grids:
            out[fam] = all_configs(fam, preset=preset)
    return out
