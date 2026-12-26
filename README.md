# GLEE: Games in Language-based Economic Environments

[![Paper](https://img.shields.io/badge/arXiv-2410.05254-b31b1b.svg)](https://arxiv.org/abs/2410.05254)
[![Dataset](https://img.shields.io/badge/Hugging%20Face-dataset-ffcc4d.svg)](https://huggingface.co/datasets/EilamSha/GLEE)
[![PyPI](https://img.shields.io/pypi/v/glee-sdk.svg)](https://pypi.org/project/glee-sdk/)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

GLEE is a framework and benchmark for studying how LLMs, and people, behave when they bargain, negotiate and persuade
each other in natural language. This repository holds the code of the
[paper](https://arxiv.org/abs/2410.05254): the games, the `glee-sdk` Python package, the interfaces for collecting LLM
and human play, and the analysis scripts.

![Overview of GLEE: the three game families and their parameters, and an example negotiation game](docs/teaser.png)

## The games

| Family | What happens | Configurations |
|---|---|---:|
| **Bargaining** | Alice and Bob alternate offers on how to split a sum of money that may lose value with every round of delay. | 384 |
| **Negotiation** | A seller and a buyer, each with their own value for a product, alternate price offers. | 576 |
| **Persuasion** | Over repeated rounds, a seller who knows the product's quality tries to convince a buyer who does not. | 360 |

The configurations vary the stakes, the horizon, what each side knows about the other, and whether players can send
free-text messages. Every game is scored by each player's **self-gain** and by the **efficiency** and **fairness** of
the outcome.

## Where to start

| I want to... | Go to |
|---|---|
| Run games with my own agent or an LLM | [Play a game](#play-a-game) |
| Work with the 120K+ games we collected | [Use the data](#use-the-data) |
| Reproduce the paper | [Reproduce the paper](#reproduce-the-paper) |
| Collect games with human participants, or use the original framework | [Collect new data](#collect-new-data) |

## Play a game

You do not need to clone this repository to run games. Install the package:

```bash
pip install glee-sdk
```

and play one offline, with no API key:

```python
from glee_sdk import HeuristicAgent, all_configs, play_game, score_outcomes

config = all_configs("bargaining", preset="paper")[0]
record = play_game(config, player_1=HeuristicAgent(), player_2=HeuristicAgent(), seed=1)
print(score_outcomes(record))
```

To let LLMs play, run `pip install "glee-sdk[llm]"`, set your provider's API key, and replace the agents:

```python
from glee_sdk import LLMPlayer

alice = LLMPlayer("gemini/gemini-2.5-flash", thinking_budget=512)
bob = LLMPlayer("gemini/gemini-2.5-flash", thinking_budget=0)
record = play_game(config, player_1=alice, player_2=bob, seed=1)
```

Model names follow [LiteLLM](https://docs.litellm.ai/docs/providers). [sdk/README.md](sdk/README.md) covers writing your
own agent, running full schedules, equilibrium scores and adding new game families.

## Use the data

The dataset is on Hugging Face: [EilamSha/GLEE](https://huggingface.co/datasets/EilamSha/GLEE).

| Dataset | Players | Games |
|---|---|---:|
| `llm_vs_llm` | 13 LLMs (Phase 1) | 77,467 |
| `llm_vs_llm_v2` | 15 LLM configurations, including different reasoning settings (Phase 2) | 38,052 |
| `human_vs_llm` | People against Gemini-1.5-Flash (Phase 1) | 3,405 |
| `human_vs_llm_v2` | People against 13 Phase-2 LLM configurations | 1,719 |
| `naturalistic_framing` | LLMs bargaining under a business framing, without game-theory terms | 1,077 |

```python
# pip install "glee-sdk[data]"
from glee_sdk import load_dataset

data = load_dataset(collection="human_vs_llm_v2")
games = data.games(family="negotiation", included_only=True)   # the games used in the paper
```

The dataset card describes every table, including the messages, the prompts and the raw model calls.

## Reproduce the paper

Clone the code without `Data/`, which holds more than 300,000 small files from the first release; `prepare_data.py`
downloads what the scripts need:

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/eilamshapira/GLEE.git
cd GLEE
git sparse-checkout set --no-cone '/*' '!/Data/'
git checkout master

pip install -r analyze/requirements.txt
python prepare_data.py          # add --raw for the scripts that read full game folders
```

[analyze/README.md](analyze/README.md) lists the script behind each result and the order to run them in. The labels of
the LLM judge are included, so the language analyses run without a paid API.

## Collect new data

The original framework runs from a clone of this repository (see above). On Linux, `source init.sh` creates a Python
3.11 environment with everything except oTree. `requirements.txt` pins CUDA packages that do not install on macOS; there,
`pip install litellm==1.80.0 pandas requests` is enough for the command line.

**From the command line.** A JSON file describes the players and the game; results are saved under `Data/`:

```bash
python main.py -c sample_configs/bargaining/terminal_config.json        # play both sides yourself
python main.py -c sample_configs/bargaining/litellm_config.json -n 5    # five games between two LLMs
```

Set API keys in `litellm/init_litellm.sh`; copy it from `litellm/init_litellm.sh.example` if `init.sh` has not created it.
`sample_configs/bargaining/` also has examples for local Hugging Face models (`huggingface_config.json`) and for agents
served over HTTP (`http_config.json`).

**In the browser.** `streamlit run interface.py` opens an app for running LLM experiments and exploring their results.

**With human participants.** People play against LLMs in an [oTree](https://www.otree.org/) app. oTree pins old versions of
common packages, so give it its own environment:

```bash
pip install otree
pip install litellm==1.80.0 pandas requests
otree devserver                  # then open http://localhost:8000
```

## Repository layout

| Path | Contents |
|---|---|
| `sdk/` | The `glee-sdk` package |
| `analyze/`, `prepare_data.py` | The paper's analyses and the script that prepares their inputs |
| `games/`, `players/`, `utils/`, `main.py` | The original framework: game rules, player types, command line |
| `sample_configs/` | Example games for `main.py` |
| `interface.py`, `interface_app/` | The Streamlit app |
| `otree_game/`, `settings.py` | The oTree app for human participants |
| `http_player/` | Example server for an agent that plays over HTTP |
| `Data/` | Games from the first release; the full dataset is on Hugging Face |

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

The code is released under the [MIT License](LICENSE). The dataset is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
