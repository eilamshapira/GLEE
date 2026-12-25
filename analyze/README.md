# Reproducing the paper's analyses

All scripts read the released dataset ([EilamSha/GLEE](https://huggingface.co/datasets/EilamSha/GLEE)).
Run everything from the repository root:

```bash
pip install -r analyze/requirements.txt
python prepare_data.py --raw          # downloads the dataset, writes output/configs/ and Data/
export RELEASE=<local copy of the dataset>   # only for scripts that take --release
```

`prepare_data.py --release DIR` uses a copy you already have. Scripts marked *raw* read the game
folders under `Data/` and need `--raw`; the others need only the tables. Outputs go to `output/`.

## Equilibrium inputs (run first)

```bash
for d in llm_vs_llm llm_vs_llm_v2 human_vs_llm human_vs_llm_v2; do python analyze/equilibrium.py --subset $d; done
python analyze/equilibrium.py --subset naturalistic_framing --family bargaining
```

## Which script produces what

| Result | Script |
|---|---|
| Game, decision, message and word counts; Phase-1 density | `game_counts.py --release $RELEASE` (raw) |
| Collection quality: completion, retries, outside option, refit without the consistency filter | `collection_quality.py --release $RELEASE` |
| Games per configuration cell | `sampling_density.py` |
| Market table | `market_table_pooled.py`, then `market_table_tex.py` |
| Agent and parameter effects, both phases | `unified_paper_tables.py` |
| Self-gain table with humans as one agent; restriction to Phase-1 configurations | `unified_human_table.py [--restrict-human-configs]` |
| Phase-2 vs Phase-1 shifts | `phase2_market_shift.py` |
| Fairness robustness, fractional logit | `fairness_robustness.py` |
| Self-play vs cross-play | `selfplay.py` |
| Pairwise heatmaps | `pair_heatmaps_combined.py` |
| Meta-game equilibria | `meta_game.py` |
| Interaction terms | `interactions_ci.py` |
| Sign consistency per model; subsampling | `per_model_effects.py`, `subsampling_robustness.py` |
| Cross-phase linking through the anchor models | `anchor_stability.py`, `anchor_stability_unified_human.py` |
| Out-of-sample RMSE | `predictive_validity.py` |
| Benchmark configuration subsets | `benchmark_configurations.py --release $RELEASE` |
| Reasoning-ladder table; persuasion distance from equilibrium | `phase2_equilibrium_report.py` |
| Known-deadline bargaining | `finite_horizon_spe.py` (raw) |
| Sensitivity of offers to the equilibrium share | `phase2_anchoring.py` |
| Adherence and payoffs, acceptance curves | `adherence_payoff_gap.py` |
| Tolerance, anchoring and deception figures | `equilibrium_figures.py` |
| Human behavior, opening-offer decomposition | `human_anchoring.py` (raw), `human_behavior.py` |
| Humans and LLMs against the same opponents | `human_same_opponent.py --release $RELEASE`, `unified_human_contrasts.py` |
| Naturalistic framing | `naturalistic_framing.py` (raw) |
| Reasoning-trace audit | `trace_audit_extract.py` (raw), `trace_audit_markers.py`, `trace_audit_judge.py --aggregate` |
| Language: message extraction | `extract_all_messages.py`, `phase2_extract_messages.py` (raw) |
| Language: judged behavior by model | `text_corpus_aggregate.py` |
| Language and purchases, information leakage | `language_effects.py [--leakage]` |
| Judge checks | `judge_robustness.py`, `judge_validation.py --criterion-only --prefix phase2_` (raw); without the flag, and with `--repeat`/`--flip`, they call paid APIs |

`show_game.py` renders any Phase-2 game as an HTML transcript. `main.py`, `ML.py` and the modules
described in `README_AGENTS.md` are the original analysis pipeline.

## Judge labels

`judge_labels/` holds the labels that the paper's language results use: one row per message (or
reasoning trace), keyed by a hash of the game and the message's position in it. They were produced by
`judge_messages_gemini.py` and `trace_audit_judge.py` with Gemini-2.5-Flash-Lite at temperature 0.
Rerunning those scripts calls a paid API; everything else runs offline.

`phase2_schedule.csv.gz` is the schedule of the Phase-2 collection, fixed before the first game.
