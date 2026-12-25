"""Out-of-sample RMSE of linear regression, XGBoost and CatBoost (Appendix D, RMSE table).

Phase-1 LLM games, 80/20 random splits, one-hot features, mean and standard deviation
over the seeds. Feature sets (--features):

  full           composite market indicator, the remaining game parameters, both agents
  market_agents  composite market indicator and both agents only

Usage:  python analyze/predictive_validity.py [--features full] [--seeds 100] [--families bargaining ...]
Output: output/predictive_validity/rmse_<features>_<family>.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from interactions_ci import PARAMS_PER_FAMILY, load_family  # noqa: E402

METRICS = ["alice_self_gain", "bob_self_gain", "efficiency", "fairness"]
OUT = "output/predictive_validity"
MARKET = {"bargaining": ["game_args_complete_information", "game_args_messages_allowed", "game_args_max_rounds"],
          "negotiation": ["game_args_complete_information", "game_args_messages_allowed", "game_args_max_rounds"],
          "persuasion": ["game_args_is_seller_know_cv", "game_args_seller_message_type", "game_args_is_myopic"]}


def models(threads):
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    return {"linear": LinearRegression,
            "xgboost": lambda: XGBRegressor(n_jobs=threads),
            "catboost": lambda: CatBoostRegressor(verbose=0, thread_count=threads, allow_writing_files=False)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--families", nargs="+", default=["bargaining", "negotiation", "persuasion"])
    ap.add_argument("--features", choices=["full", "market_agents"], default="full")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for fam in a.families:
        rows = []
        d = load_family(fam, f"output/configs/llm_vs_llm_{fam}_with_stats.csv")
        feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
        d["market"] = d[MARKET[fam]].astype(str).agg("|".join, axis=1)
        feats = ["market"] + ([c for c in feats if c not in MARKET[fam]] if a.features == "full" else [])
        feats += ["player_1_args_model_name", "player_2_args_model_name"]
        for metric in METRICS:
            x = d.dropna(subset=[metric])
            X, y = pd.get_dummies(x[feats].astype(str)).astype(float).to_numpy(), x[metric].to_numpy(float)
            err = {}
            for seed in range(a.seeds):
                Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=seed)
                for name, make in models(a.threads).items():
                    p = make().fit(Xa, ya).predict(Xb)
                    err.setdefault(name, []).append(np.sqrt(np.mean((p - yb) ** 2)))
            rows += [dict(family=fam, metric=metric, model=k, rmse=np.mean(v), sd=np.std(v)) for k, v in err.items()]
            print(fam, metric, {k: f"{np.mean(v):.3f} ± {np.std(v):.3f}" for k, v in err.items()}, flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/rmse_{a.features}_{fam}.csv", index=False)


if __name__ == "__main__":
    main()
