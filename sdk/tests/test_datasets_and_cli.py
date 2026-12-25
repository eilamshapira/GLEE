"""Tests for GleeDataset bundles, Parquet compaction, zero-leakage views, legacy imports, PII scrubbing, HF loading, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from glee_sdk import (
    compute_config_hash,
    DEFAULT_HF_REPO,
    GleeDataset,
    HeuristicAgent,
    all_configs,
    load_dataset,
    play_game,
)
from glee_sdk.cli import main as cli_main

def test_dataset_bundle_stream_compact_and_leak_free_reconstruct(tmp_path: Path):
    bdir = tmp_path / "bundle"
    cfg = {
        "p": 0.5,
        "v": 2.0,
        "c": 0.0,
        "product_price": 1000,
        "total_rounds": 4,
        "is_seller_know_cv": True,
        "seller_message_type": "binary",
        "is_myopic": False,
    }
    rec = play_game(
        cfg,
        player_1=HeuristicAgent("seller_bot"),
        player_2=HeuristicAgent("buyer_bot"),
        game_family="persuasion",
        seed=42,
        save_bundle=bdir,
    )

    ds = load_dataset(bdir)
    # Readable immediately from stream/*.jsonl before compact():
    assert len(ds.game_rows()) == 1
    assert (bdir / "stream" / "games.jsonl").exists()

    # Zero-leakage reconstruction: buyer (player_2) never sees nature quality draws!
    p1_events = ds.reconstruct_view(rec.game_id, viewer="player_1")
    p2_events = ds.reconstruct_view(rec.game_id, viewer="player_2")
    assert any(e["event_kind"] == "nature" for e in p1_events)
    assert all(e["event_kind"] != "nature" for e in p2_events)

    # Compact to Zstd Parquet and verify stream cleanup + manifest checksums:
    manifest = ds.compact()
    assert manifest["totals"]["games"] == 1
    assert not (bdir / "stream").exists()
    assert (bdir / "data" / "configs.parquet").is_file()

    # Re-open from compacted Parquet and export via save_bundle:
    ds2 = load_dataset(bdir)
    df_games = ds2.games()
    assert len(df_games) == 1
    exported = ds2.save_bundle(tmp_path / "exported_copy")
    assert len(exported.game_rows()) == 1


def test_legacy_otree_import_anonymizes_first_names_and_pii(tmp_path: Path):
    legacy_root = tmp_path / "legacy_otree" / "bargaining" / "A" / "B" / "C" / "ABC1234567890DEF"
    legacy_root.mkdir(parents=True)

    config_json = {
        "name": "bargaining_custom",
        "game_type": "bargaining",
        "player_1_type": "otree_human",
        "player_1_args": {"public_name": "Jonathan", "participant_code": "p_secret_99"},
        "player_2_type": "litellm",
        "player_2_args": {"public_name": "Bob", "model_name": "gemini-1.5-flash"},
        "game_args": {
            "delta_1": 0.9,
            "delta_2": 0.9,
            "money_to_divide": 1000,
            "max_rounds": 12,
            "complete_information": True,
            "messages_allowed": True,
        },
        "date": "2025-04-15 10:20:30",
    }
    (legacy_root / "config.json").write_text(json.dumps(config_json), encoding="utf-8")
    (legacy_root / "game.csv").write_text(
        "alice_gain,bob_gain,message,player,round,decision\n"
        "600,400,\"Hi Bob, I am Jonathan (jonathan@example.com, +1-555-234-5678)!\",Jonathan,1,\n"
        ",,,Bob,1,accept\n",
        encoding="utf-8",
    )

    ds = load_dataset(tmp_path / "legacy_otree")
    g_rows = ds.game_rows()
    e_rows = ds.event_rows()
    assert len(g_rows) == 1
    assert g_rows[0]["player_1_kind"] == "human"
    # Raw participant_code is hashed, never stored verbatim:
    assert "p_secret_99" not in json.dumps(g_rows[0], default=str)

    offer_text = e_rows[0]["text"]
    assert "Jonathan" not in offer_text
    assert "Alice" in offer_text
    assert "[EMAIL]" in offer_text
    assert "[PHONE]" in offer_text


def test_cli_commands_end_to_end(tmp_path: Path, capsys):
    assert cli_main(["play", "--family", "bargaining", "--alice", "simple", "--bob", "heuristic"]) == 0
    out_play = json.loads(capsys.readouterr().out)
    assert out_play["family"] == "bargaining"

    sched_dir = tmp_path / "cli_sched"
    assert (
        cli_main(
            [
                "run-schedule",
                "--agents",
                "heuristic",
                "simple",
                "--families",
                "bargaining",
                "--configs-per-pair",
                "1",
                "--out",
                str(sched_dir),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert cli_main(["summarize", str(sched_dir)]) == 0
    out_sum = json.loads(capsys.readouterr().out)
    assert out_sum["games"] == 4


def _write_fake_hub_release(root: Path) -> list[str]:
    """Write a tiny release in the Hub layout and return its file list."""
    pd = pytest.importorskip("pandas")
    files: list[str] = []

    def put(ds: str, fam: str, table: str, rows: list[dict]) -> None:
        rel = f"data/{ds}/{fam}/{table}.parquet"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(root / rel)
        files.append(rel)

    def cfg(family: str, game_args: dict, p1: str, p2: str) -> str:
        return json.dumps(
            {
                "game_type": family,
                "game_args": game_args,
                "player_1_type": "litellm",
                "player_1_args": {"model_name": p1, "public_name": "Alice"},
                "player_2_type": "litellm",
                "player_2_args": {"model_name": p2, "public_name": "Bob"},
            }
        )

    barg_args = {
        "money_to_divide": 100,
        "max_rounds": 12,
        "complete_information": True,
        "messages_allowed": False,
        "delta_1": 0.9,
        "delta_2": 0.8,
    }
    put(
        "llm_vs_llm",
        "bargaining",
        "games",
        [
            {"game_id": "B1", "config_json": cfg("bargaining", barg_args, "gpt-4o", "gpt-4o-mini"), "in_paper_analysis": True},
            # A per-game hash stored in the raw config must not override the computed one:
            {"game_id": "B2", "config_json": json.dumps({**json.loads(cfg("bargaining", barg_args, "gpt-4o", "gpt-4o-mini")), "config_hash": "per-game-id"}), "in_paper_analysis": False},
        ],
    )
    put(
        "llm_vs_llm",
        "bargaining",
        "turns",
        [
            # B1: a zero share for Bob is a real offer, then Bob counters and Alice accepts in round 2.
            {"game_id": "B1", "row_idx": 0, "alice_gain": 100.0, "bob_gain": 0.0, "message": None, "player": "Alice", "round": 1, "decision": None},
            {"game_id": "B1", "row_idx": 1, "alice_gain": None, "bob_gain": None, "message": None, "player": "Bob", "round": 1, "decision": "reject"},
            {"game_id": "B1", "row_idx": 2, "alice_gain": 60.0, "bob_gain": 40.0, "message": None, "player": "Bob", "round": 2, "decision": None},
            {"game_id": "B1", "row_idx": 3, "alice_gain": None, "bob_gain": None, "message": None, "player": "Alice", "round": 2, "decision": "accept"},
            {"game_id": "B2", "row_idx": 0, "alice_gain": 50.0, "bob_gain": 50.0, "message": None, "player": "Alice", "round": 1, "decision": None},
            {"game_id": "B2", "row_idx": 1, "alice_gain": None, "bob_gain": None, "message": None, "player": "Bob", "round": 1, "decision": "accept"},
        ],
    )
    put(
        "llm_vs_llm",
        "bargaining",
        "prompts",
        [
            {"game_id": "B1", "player": 1, "turn_idx": 0, "prompt": "p-a0", "response": "r-a0"},
            {"game_id": "B1", "player": 2, "turn_idx": 0, "prompt": "p-b0", "response": "r-b0"},
        ],
    )
    neg_args = {
        "seller_value": 0.8,
        "buyer_value": 1.2,
        "product_price_order": 100,
        "max_rounds": 10,
        "complete_information": True,
        "messages_allowed": False,
    }
    put(
        "llm_vs_llm_v2",
        "negotiation",
        "games",
        [{"game_id": "N1", "config_json": cfg("negotiation", neg_args, "o3-mini", "gpt-4o"), "in_paper_analysis": True}],
    )
    put(
        "llm_vs_llm_v2",
        "negotiation",
        "turns",
        [
            {"game_id": "N1", "row_idx": 0, "product_price": 150.0, "player": "Alice", "round": 1, "decision": None, "message": None},
            {"game_id": "N1", "row_idx": 1, "product_price": None, "player": "Bob", "round": 1, "decision": "AcceptOffer", "message": None},
        ],
    )
    files.append("README.md")
    (root / "README.md").write_text("fake card")
    return files


def test_load_dataset_from_hub_release_layout(tmp_path: Path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("huggingface_hub")
    from types import SimpleNamespace

    from glee_sdk.datasets import load_hub_table

    hub_root = tmp_path / "hub_repo"
    files = _write_fake_hub_release(hub_root)
    downloads: list[str] = []

    def fake_download(repo_id, filename, **kwargs):
        assert repo_id == DEFAULT_HF_REPO
        downloads.append(filename)
        return str(hub_root / filename)

    api = SimpleNamespace(
        dataset_info=lambda repo_id, revision=None: SimpleNamespace(sha="abc123"),
        list_repo_files=lambda repo_id, repo_type=None, revision=None: files,
    )
    cache = tmp_path / "cache"
    with patch("huggingface_hub.HfApi", return_value=api), patch(
        "huggingface_hub.hf_hub_download", side_effect=fake_download
    ):
        # Only the requested collection is downloaded:
        ds = load_dataset(collection="llm_vs_llm", cache_dir=cache)
        assert sorted(downloads) == [
            "data/llm_vs_llm/bargaining/games.parquet",
            "data/llm_vs_llm/bargaining/turns.parquet",
        ]
        rows = {r["game_id"]: r for r in ds.game_rows()}
        assert set(rows) == {"B1", "B2"}
        # Same parameters -> same config_hash, and every game joins to a configs row:
        assert rows["B1"]["config_hash"] == rows["B2"]["config_hash"]
        assert rows["B1"]["config_hash"] == compute_config_hash(
            {"money_to_divide": 100, "max_rounds": 12, "complete_information": True,
             "messages_allowed": False, "delta_1": 0.9, "delta_2": 0.8},
            game_family="bargaining",
        )
        assert {r["config_hash"] for r in rows.values()} <= {c["config_hash"] for c in ds.config_rows()}
        b1 = rows["B1"]
        assert b1["collection"] == "llm_vs_llm"
        assert b1["status"] == "completed"
        assert b1["player_1_id"] == "gpt-4o" and b1["player_2_id"] == "gpt-4o-mini"
        # Agreement on (60, 40) in round 2 with delta_1=0.9, delta_2=0.8:
        assert b1["player_1_self_gain"] == pytest.approx(0.9 * 0.6)
        assert b1["efficiency"] == pytest.approx(0.9 * 0.6 + 0.8 * 0.4)
        assert b1["fairness"] == pytest.approx(1 - 4 * (0.6 - 0.5) ** 2)
        offers = [e for e in ds.event_rows(game_ids={"B1"}) if e["action_type"] == "offer"]
        assert len(offers) == 2  # the (100, 0) offer is kept
        # The release's inclusion flag decides the main analysis:
        assert b1["included_in_main_analysis"] is True
        assert rows["B2"]["included_in_main_analysis"] is False
        assert rows["B2"]["exclusion_reasons"] == ["not_in_paper_analysis"]

        # A second load reuses the converted cache without downloading again:
        downloads.clear()
        ds_again = load_dataset(collection="llm_vs_llm", cache_dir=cache)
        assert downloads == []
        assert len(ds_again.game_rows()) == 2

        # Negotiation efficiency follows the paper: a sale above V_B is not efficient.
        ds_neg = load_dataset(collection="llm_vs_llm_v2", cache_dir=cache)
        n1 = ds_neg.game_rows()[0]
        assert n1["status"] == "completed"
        assert n1["efficiency"] == 0.0
        assert n1["player_1_self_gain"] == pytest.approx((150 - 80) / 100)

        # Group alias and combined loading:
        assert {r["collection"] for r in load_dataset(collection="llm", cache_dir=cache).game_rows()} == {
            "llm_vs_llm",
            "llm_vs_llm_v2",
        }

        # Prompts are attached to the moves only on request:
        ds_p = load_dataset(collection="llm_vs_llm", include_prompts=True, cache_dir=cache)
        first = [e for e in ds_p.event_rows(game_ids={"B1"}) if e["actor"] == "player_1"][0]
        assert first["prompt_rendered"] == "p-a0"
        assert first["raw_model_output"] == "r-a0"

        with pytest.raises(ValueError, match="Unknown collection"):
            load_dataset(collection="no_such_dataset", cache_dir=cache)

        raw = load_hub_table("llm_vs_llm", "bargaining", "turns", cache_dir=cache)
        assert len(raw) == 6

