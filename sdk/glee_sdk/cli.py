"""Command-line interface for ``glee-sdk``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from glee_sdk.agents.heuristic import HeuristicAgent, SimpleAgent
from glee_sdk.configs import all_configs
from glee_sdk.datasets.legacy_import import import_legacy_tree
from glee_sdk.datasets.loader import load_dataset
from glee_sdk.metrics.outcomes import summarize_outcomes
from glee_sdk.registry import list_families
from glee_sdk.runner.local import play_game, run_schedule

_BUILTIN_AGENTS = {
    "heuristic": HeuristicAgent,
    "simple": SimpleAgent,
}


def _resolve_cli_agent(spec: str):
    key = spec.strip().lower()
    if key in _BUILTIN_AGENTS:
        return _BUILTIN_AGENTS[key]()
    from glee_sdk.agents.llm import LLMPlayer

    return LLMPlayer(spec)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glee-sdk",
        description="Run, convert, and analyze GLEE economic game simulations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_play = sub.add_parser("play", help="Play a single local game and print its summary.")
    p_play.add_argument("--family", default="bargaining", choices=list_families())
    p_play.add_argument("--preset", default="competition")
    p_play.add_argument("--alice", default="simple", help="Built-in agent name or LiteLLM model string.")
    p_play.add_argument("--bob", default="heuristic", help="Built-in agent name or LiteLLM model string.")
    p_play.add_argument("--seed", type=int, default=42)
    p_play.add_argument("--protocol", default="platform", choices=["platform", "classic"])
    p_play.add_argument("--framing", default="canonical", choices=["canonical", "naturalistic_business"])

    p_sched = sub.add_parser("run-schedule", help="Run a reproducible multi-game schedule to a bundle.")
    p_sched.add_argument("--agents", nargs="+", default=["heuristic", "simple"])
    p_sched.add_argument("--families", nargs="+", default=None)
    p_sched.add_argument("--preset", default="competition")
    p_sched.add_argument("--configs-per-pair", type=int, default=5)
    p_sched.add_argument("--concurrency", type=int, default=1)
    p_sched.add_argument("--seed", type=int, default=42)
    p_sched.add_argument("--out", required=True, help="Output bundle directory.")

    p_conv = sub.add_parser("convert-legacy", help="Convert a legacy GLEE folder tree to a Parquet bundle.")
    p_conv.add_argument("source", help="Legacy Data/ or export directory.")
    p_conv.add_argument("out", help="Output GLEE bundle directory.")
    p_conv.add_argument("--collection", default=None)
    p_conv.add_argument("--family", default=None)
    p_conv.add_argument("--included-ids-file", default=None, help="Optional newline/JSON list of included game_ids.")
    p_conv.add_argument("--limit", type=int, default=None)

    p_sum = sub.add_parser("summarize", help="Print outcome summary statistics for a dataset source.")
    p_sum.add_argument("source", help="Local bundle path, legacy tree path, or HF repo ID.")
    p_sum.add_argument("--collection", default=None)
    p_sum.add_argument("--family", default=None)

    args = parser.parse_args(argv)

    if args.command == "play":
        cfg = all_configs(args.family, preset=args.preset)[0]
        rec = play_game(
            cfg,
            player_1=_resolve_cli_agent(args.alice),
            player_2=_resolve_cli_agent(args.bob),
            game_family=args.family,
            seed=args.seed,
            protocol=args.protocol,
            framing=args.framing,
        )
        print(
            json.dumps(
                {
                    "game_id": rec.game_id,
                    "family": rec.game_family,
                    "status": rec.status,
                    "payoffs": rec.payoffs,
                    "outcomes": rec.outcomes,
                    "events": len(rec.events),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "run-schedule":
        agents = [_resolve_cli_agent(a) for a in args.agents]
        recs = run_schedule(
            agents,
            game_families=args.families,
            preset=args.preset,
            configs_per_pair=args.configs_per_pair,
            concurrency=args.concurrency,
            seed=args.seed,
            save_dir=args.out,
        )
        print(json.dumps(summarize_outcomes(recs), indent=2))
        return 0

    def _load_id_set(path_str: str | None) -> set[str] | None:
        if not path_str:
            return None
        from pathlib import Path

        raw = Path(path_str).read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            return {str(x) for x in json.loads(raw)}
        return {line.strip() for line in raw.splitlines() if line.strip() and not line.startswith("#")}

    if args.command == "convert-legacy":
        ds = import_legacy_tree(
            args.source,
            output_dir=args.out,
            collection=args.collection,
            family=args.family,
            included_game_ids=_load_id_set(args.included_ids_file),
            compact=True,
            limit=args.limit,
        )
        print(ds.manifest_path.read_text(encoding="utf-8"))
        return 0

    if args.command == "summarize":
        ds = load_dataset(args.source, collection=args.collection, family=args.family)
        rows = ds.game_rows(collection=args.collection, family=args.family)
        print(json.dumps(summarize_outcomes(rows), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
