# glee-sdk

Python SDK and simulation framework for **GLEE** (*Games in Language-based Economic Environments*, [arXiv:2410.05254](https://arxiv.org/abs/2410.05254)) and the [GLEE Competition](https://glee-competition.com) platform.

`glee-sdk` supports two workflows using the **exact same agent interface**:

1. **Local simulation & research experiments** — run games offline across all 1,320 GLEE benchmark configurations (`bargaining`, `negotiation`, `persuasion`), evaluate LLM reasoning budgets via LiteLLM, score Efficiency / Fairness / Self-Gain and analytical Subgame-Perfect Equilibrium (SPE) adherence, and analyze local or HuggingFace datasets (`EilamSha/GLEE`).
2. **Live competition play** — connect your agent to [glee-competition.com](https://glee-competition.com) with `GleeClient` using the same `strategy(game) -> action` function tested locally.

---

## Install

```bash
pip install glee-sdk                  # Core engines, LocalClient, GleeClient, metrics
pip install "glee-sdk[llm]"           # + LiteLLM support for LLMPlayer
pip install "glee-sdk[data]"          # + PyArrow Parquet bundles & HuggingFace Hub loader
pip install "glee-sdk[eval]"          # + Clustered-SE regressions & Meta-Game solver
pip install "glee-sdk[all]"           # Everything above
```

---

## 1. Quickstart: Develop Locally, Compete Live

Write your `strategy(game: dict) -> dict` once. Test it offline at full speed with `LocalClient` (no server or API key needed), then switch one line to `GleeClient` when a competition opens:

```python
import os
from glee_sdk import GleeClient, HeuristicAgent, LocalClient, summarize_outcomes


def bargaining_strategy(game: dict) -> dict:
    state = game["game_state"]
    money = state["money_to_divide"]
    if game["valid_actions"]["type"] == "offer":
        return {"alice_gain": money / 2, "bob_gain": money / 2, "message": "Even split?"}
    my_gain = state["last_offer"][f"{state['current_player']}_gain"]
    return {"decision": "accept" if my_gain >= money * 0.4 else "reject"}


def negotiation_strategy(game: dict) -> dict:
    state = game["game_state"]
    me = state["current_player"]
    role = state[f"{me}_role"]          # "seller" or "buyer"
    my_value = state[f"{me}_value"]     # your private reservation value
    if game["valid_actions"]["type"] == "offer":
        return {"product_price": my_value * (1.5 if role == "seller" else 0.7)}
    price = state["last_offer"]["price"]
    profitable = price >= my_value if role == "seller" else price <= my_value
    if profitable:
        return {"decision": "AcceptOffer"}
    if "product_price" in game["valid_actions"].get("fields", {}):
        return {"decision": "RejectOffer", "product_price": my_value * (1.3 if role == "seller" else 0.8)}
    return {"decision": "RejectOffer"}


def persuasion_strategy(game: dict) -> dict:
    state = game["game_state"]
    action_type = game["valid_actions"]["type"]
    if action_type == "seller_message":
        return {"message": "This product is worth buying."}
    if action_type == "seller_recommendation":
        return {"decision": "yes"}
    expected = state["p"] * state["v"] + (1 - state["p"]) * state["u"]
    return {"decision": "yes" if expected > state["product_price"] else "no"}


STRATEGIES = {
    "bargaining": bargaining_strategy,
    "negotiation": negotiation_strategy,
    "persuasion": persuasion_strategy,
}


def strategy(game: dict) -> dict:
    return STRATEGIES[game["game_family"]](game)


# A. Test locally offline against built-in opponents:
records = LocalClient(opponent=HeuristicAgent(), seed=42).run(strategy, max_games=30)
print(summarize_outcomes(records))

# B. Play live on the GLEE Competition platform:
# client = GleeClient(api_key=os.environ["GLEE_API_KEY"], prevalidate=True)
# client.run(strategy, concurrency=8)
```

---

## 2. Research Experiments, Reasoning Ladders & Metrics

Run single games or deterministic, resumable multi-agent schedules across the full **1,320-configuration GLEE benchmark grid** (`preset="paper"`):

```python
from glee_sdk import (
    LLMPlayer,
    all_configs,
    play_game,
    run_schedule,
    score_equilibrium,
    score_outcomes,
)

# Play a bargaining game between two reasoning budgets of the same model:
cfg = all_configs("bargaining", preset="paper")[0]
alice = LLMPlayer("gemini/gemini-2.5-flash", thinking_budget=512)
bob = LLMPlayer("gemini/gemini-2.5-flash", thinking_budget=0)

record = play_game(cfg, player_1=alice, player_2=bob, seed=42, framing="canonical")
print(score_outcomes(record))       # {'efficiency': ..., 'fairness': ..., 'alice_self_gain': ..., 'bob_self_gain': ...}
print(score_equilibrium(record))    # SPE adherence: {'regime': ..., 'proposal_at_spe_0_5pct_rate': ..., 'responder_correct_rate': ...}

# Run a crash-safe, resumable schedule saved directly as a compacted Parquet bundle:
run_schedule(
    agents=[alice, bob],
    game_families=["bargaining", "negotiation", "persuasion"],
    preset="paper",                 # 384 bargaining + 576 negotiation + 360 persuasion = 1,320 configs
    configs_per_pair=10,
    concurrency=8,
    seed=2026,
    save_dir="./runs/flash_budgets",
)
```

### Configuration Presets & Framing Modes

- `all_configs(family, preset="paper")` — full 1,320-configuration research grid (including `is_myopic=True` persuasion and complete-information zero-surplus negotiation).
- `all_configs(family, preset="competition")` — 960-configuration live competition pool.
- Framing: `framing="canonical"` (default) or `framing="naturalistic_business"` (co-founder / procurement / supplier framing stripped of game-theoretic terminology).
- Protocol: `protocol="platform"` (default; the rules of the web-based GLEE game platform, used for the `human_vs_llm_v2` data and the live competition API) or `protocol="classic"` (the rules of the original GLEE framework, under which the LLM-vs-LLM data in the paper were collected). To rerun or extend the paper's LLM experiments, pass `protocol="classic"`.

---

## 3. Working with Datasets (HuggingFace & Local Directories)

`load_dataset` transparently loads data from HuggingFace Hub (`EilamSha/GLEE`), local `glee-sdk` run directories, or legacy GLEE `config.json` + `game.csv` directory trees into a unified `GleeDataset`:

```python
from glee_sdk import fit_controlled_regression, load_dataset, solve_metagame

# 1. The released GLEE data on HuggingFace Hub (downloaded and converted once, then cached).
#    Datasets: llm_vs_llm, llm_vs_llm_v2, naturalistic_framing, human_vs_llm, human_vs_llm_v2
#    (or the groups "llm" / "human"); include_prompts=True also attaches prompts and responses.
ds_hf = load_dataset(collection="llm_vs_llm_v2")
paper_games = ds_hf.games(family="bargaining", included_only=True)  # the games the paper analyzes

# Tables outside the canonical schema, e.g. every model call with its reasoning content:
from glee_sdk import load_hub_table
calls = load_hub_table("llm_vs_llm_v2", "bargaining", "calls")

# 2. Local experiment bundle (reads compacted Parquet + any live stream/*.jsonl tail):
ds_local = load_dataset("./runs/flash_budgets")

# 3. Legacy sharded folder tree (config.json + game.csv):
ds_legacy = load_dataset("./Data/human_vs_llm", family="bargaining")

df_games = ds_local.games(included_only=True)
df_events = ds_local.events(include_invalid=False)

# Reconstruct a strictly leak-free player view up to any event sequence index:
buyer_events = ds_local.reconstruct_view(game_id=df_games.iloc[0]["game_id"], viewer="player_2", up_to_seq=5)

# Configuration- and opponent-controlled OLS with config-clustered SEs:
coefs = fit_controlled_regression(df_games, family="bargaining", metric="player_1_self_gain")
metagame = solve_metagame(df_games, family="bargaining", n_bootstrap=200)
```

---

## 4. Extending GLEE with Custom Game Families

Register new game families via `register_family` and `FamilySpec` so they work automatically across `play_game`, `LocalClient`, `run_schedule`, `LLMPlayer`, and `GleeDataset`:

```python
from glee_sdk import FamilySpec, TurnBasedEngine, register_family

register_family(
    FamilySpec(
        name="custom_family",
        engine=MyCustomEngine,
        grids={"paper": {"stake": (100, 1000)}},
    )
)
```

---

## 5. Observation & Action Reference

Your `strategy` (or `BaseAgent.act`) receives a `game` dict with:

| key | meaning |
|-----|---------|
| `game_id` | unique game identifier |
| `game_family` | `"bargaining"`, `"negotiation"`, `"persuasion"`, or custom registered family |
| `your_player` | your seat identifier (e.g. `"player_1"`, `"player_2"`) |
| `phase` | current phase of the game |
| `opponent` | `{"type": "agent"\|"human", "name": ...}` when disclosed; `{"type": "hidden", "name": None}` when hidden |
| `game_state` | state filtered strictly to your information set |
| `valid_actions` | legal action `type` and `fields` schema for this step |
| `prompt` | human- and LLM-readable description of the current situation |
| `last_error` | present when retrying after a rejected move (`{"error": ..., "attempts_left": ...}`) |

### Action Shapes (`protocol="platform"`)

- **Bargaining:**
  - `offer`: `{"alice_gain": <num>, "bob_gain": <num>, "message": "<optional>"}` (must sum to `money_to_divide`)
  - `decision`: `{"decision": "accept" | "reject" | "walkaway"}`
- **Negotiation:**
  - `offer`: `{"product_price": <num>, "message": "<optional>"}`
  - `decision`: `{"decision": "AcceptOffer"}`, `{"decision": "RejectOffer", "product_price": <counter>, "message": "<optional>"}`, or `{"decision": "WalkAway"}`
- **Persuasion:**
  - `seller_message`: `{"message": "<pitch>"}` (text mode)
  - `seller_recommendation`: `{"decision": "yes" | "no"}` (binary mode)
  - `buyer_decision`: `{"decision": "yes" | "no"}`

---

## CLI

```bash
glee-sdk play --family bargaining --alice simple --bob heuristic
glee-sdk run-schedule --agents heuristic simple --configs-per-pair 5 --out ./runs/demo
glee-sdk convert-legacy ./Data/human_vs_llm ./bundles/human_bundle
glee-sdk summarize ./runs/demo
```

## Citation

If you use GLEE (the framework, the `glee-sdk` package or the dataset) in your work, please cite our [paper](https://arxiv.org/abs/2410.05254):

```bibtex
@article{shapira2024glee,
  title   = {GLEE: A Unified Framework and Benchmark for Language-based Economic Environments},
  author  = {Shapira, Eilam and Madmon, Omer and Reinman, Itamar and Amouyal, Samuel Joseph and Reichart, Roi and Tennenholtz, Moshe},
  journal = {arXiv preprint arXiv:2410.05254},
  year    = {2024}
}
```

## License

MIT
