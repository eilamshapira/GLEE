"""End-to-end research quickstart: local experiments, SPE scoring, and dataset bundles."""

from __future__ import annotations

from pathlib import Path
import tempfile

from glee_sdk import (
    HeuristicAgent,
    SimpleAgent,
    all_configs,
    load_dataset,
    play_game,
    run_schedule,
    score_equilibrium,
    score_outcomes,
    summarize_outcomes,
)


def main() -> None:
    # 1. Single-game local evaluation on a configuration of the paper grid:
    cfg = all_configs("bargaining", preset="paper")[0]
    record = play_game(
        cfg,
        player_1=SimpleAgent(),
        player_2=HeuristicAgent(),
        seed=42,
    )
    print("Single game outcomes:", score_outcomes(record))
    print("SPE adherence:", score_equilibrium(record))

    # 2. Multi-agent reproducible schedule saved to a Parquet bundle:
    with tempfile.TemporaryDirectory() as tmp:
        bundle_path = Path(tmp) / "demo_experiment"
        records = run_schedule(
            [HeuristicAgent("heuristic"), SimpleAgent("simple")],
            game_families=["bargaining", "negotiation", "persuasion"],
            preset="paper",
            configs_per_pair=2,
            seed=123,
            concurrency=4,
            save_dir=bundle_path,
        )
        print("Schedule summary:", summarize_outcomes(records))

        ds = load_dataset(bundle_path)
        print("Loaded compacted bundle rows:", len(ds.game_rows()), "games,", len(ds.event_rows()), "events")


if __name__ == "__main__":
    main()
