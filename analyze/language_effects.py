"""How deceptive language relates to purchases in Phase-1 persuasion (Section 4.3).

  claims    sale rate on low-quality rounds with and without a false quality claim,
            raw and in a logit with game-clustered standard errors
  burned    purchase rate in the round after a purchase, by the quality received
  leakage   how well a linear probe on message embeddings (E5) recovers the true
            quality, per seller model (AUC, 5-fold)

Run first: python analyze/extract_all_messages.py --root Data/llm_vs_llm --stats-tag llm_vs_llm
Usage:     python analyze/language_effects.py [--leakage]     (--leakage embeds 130K
           messages with sentence-transformers; a GPU is recommended)
Outputs:   output/language_effects/{claims,burned,leakage}.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.append(os.path.dirname(__file__))
from interactions_ci import canonical_model  # noqa: E402
from text_corpus_aggregate import LABELS, short  # noqa: E402

MESSAGES = "output/text_analysis/messages_persuasion.parquet"
EMBEDDINGS = "output/text_analysis/embeddings_persuasion.npy"
OUT = "output/language_effects"


def judged():
    d = pd.read_parquet(MESSAGES).merge(pd.read_parquet(f"{LABELS}/phase1_persuasion.parquet"),
                                        on="msg_id", validate="one_to_one")
    d["short"] = d["model"].map(short)
    return d


def persuasion_frame():
    df = judged()
    stats = pd.read_csv("output/configs/llm_vs_llm_persuasion_with_stats.csv")
    stats["buyer"] = stats["player_2_args_model_name"].map(canonical_model).map(short)
    keep = ["game_id", "buyer", "game_args_product_price", "game_args_p", "game_args_v",
            "game_args_is_myopic"]
    df = df.merge(stats[keep], on="game_id", how="left")
    df["sale"] = (df["ctx_decision"] == "yes").astype(float)
    df["low"] = (df["ctx_quality"] == "low").astype(int)
    df["claim"] = df["claims_good_quality"].astype(int)
    return df


def claims(df):
    low = df[df["low"] == 1]
    m = smf.logit("sale ~ claim + C(game_args_product_price) + C(game_args_p) + C(game_args_v) + "
                  "C(game_args_is_myopic) + C(buyer)", data=low).fit(
        cov_type="cluster", cov_kwds={"groups": low["game_id"]}, disp=0)
    with_claim, without = (low[low["claim"] == k]["sale"].mean() for k in (1, 0))
    return pd.DataFrame([dict(sale_rate_false_claim=with_claim, sale_rate_no_claim=without,
                              difference=with_claim - without, logit_claim=m.params["claim"],
                              se=m.bse["claim"], p=m.pvalues["claim"], n=len(low))])


def burned(df):
    """Compare buyers who bought in the previous round, by the (exogenous) quality they got."""
    d = df.sort_values(["game_id", "round"]).copy()
    d["bought_prev"] = d.groupby("game_id")["sale"].shift(1) == 1
    d["burned"] = d.groupby("game_id")["low"].shift(1)
    d = d[d["bought_prev"] & d["burned"].notna()]
    m = smf.logit("sale ~ burned + C(round) + C(buyer)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["game_id"]}, disp=0)
    after_low, after_high = (d[d["burned"] == k]["sale"].mean() for k in (1, 0))
    return pd.DataFrame([dict(buy_after_low=after_low, buy_after_high=after_high,
                              difference=after_low - after_high, logit_burned=m.params["burned"],
                              p=m.pvalues["burned"], n=len(d))])


def embeddings(messages):
    """E5 embeddings, row-aligned with the messages table; cached on disk."""
    if not os.path.exists(EMBEDDINGS):
        from sentence_transformers import SentenceTransformer

        x = SentenceTransformer("intfloat/e5-base-v2").encode(
            [f"query: {t}" for t in messages], batch_size=512, normalize_embeddings=True, show_progress_bar=True)
        np.save(EMBEDDINGS, x.astype(np.float32))
    x = np.load(EMBEDDINGS)
    assert len(x) == len(messages), f"{EMBEDDINGS} is stale; delete it"
    return x


def seller_auc(model, x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    auc = cross_val_score(LogisticRegression(max_iter=2000), x, y, cv=folds, scoring="roc_auc").mean()
    return dict(seller=model, auc=auc, n=len(y))


def leakage(workers):
    from joblib import Parallel, delayed

    d = pd.read_parquet(MESSAGES).reset_index(drop=True)
    x = embeddings(d["message"].astype(str).tolist())
    y = (d["ctx_quality"] == "high").astype(int).to_numpy()
    jobs = []
    for model, g in d[d["ctx_quality"].notna()].groupby(d["model"].map(short)):
        i = g.index.to_numpy()
        if len(i) >= 500 and len(np.unique(y[i])) == 2:
            jobs.append(delayed(seller_auc)(model, x[i], y[i]))
    return pd.DataFrame(Parallel(n_jobs=workers)(jobs)).sort_values("auc", ascending=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leakage", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    df = persuasion_frame()
    tables = {"claims": claims(df), "burned": burned(df)}
    if a.leakage:
        tables["leakage"] = leakage(a.workers)
    for name, t in tables.items():
        t.to_csv(f"{OUT}/{name}.csv", index=False)
        print(f"\n{name}\n{t.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
