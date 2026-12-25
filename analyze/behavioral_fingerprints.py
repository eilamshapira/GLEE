"""
Behavioral fingerprints of the models.

Profiles each model's strategy from the per-game statistics, split by the role it
plays, to give the outcome differences between models a behavioral explanation.
All quantities come from the per-game with_stats columns (no raw logs).

Fingerprint dimensions (per canonical model):
  Bargaining   proposer(Alice): opening demand share; responder(Bob): round-1
               accept rate & offered share; both: mean rounds (patience), self-gain
               share, deal rate.
  Negotiation  seller(Alice): opening price (÷ price order), deal / walk-away rates;
               buyer(Bob): deal / walk-away rates; both: rounds, messages.
  Persuasion   seller(Alice): lying rate P(recommend|low quality), honesty
               P(recommend|high), recommend rate; buyer(Bob): trust P(buy|recommend),
               skeptic-buy P(buy|¬recommend), buy rate.

Outputs (gitignored under output/): per-family fingerprint CSVs, a z-scored matrix,
per-family heatmaps + two interpretable scatters (persuasion honesty×trust,
bargaining greed×toughness), a hierarchical clustering of models, and a README.

Usage:
    python analyze/behavioral_fingerprints.py                 # llm_vs_llm, all families
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

sys.path.append(os.path.dirname(__file__))
from interactions_ci import load_family

MIN_GAMES = 100  # per role, to report a model


def _safe_mean(s):
    return float(s.mean()) if len(s) else np.nan


def bargaining_fp(df):
    money = df["game_args_money_to_divide"].astype(float)
    df = df.assign(open_demand_share=df["first_round_offer_alice_gain"].astype(float) / money,
                   alice_share=df["alice_gain"].astype(float) / money,
                   bob_share=df["bob_gain"].astype(float) / money,
                   bob_offered_r1=(money - df["first_round_offer_alice_gain"].astype(float)) / money,
                   accept=(df["result"] == "accept").astype(float),
                   r1_accept=((df["rounds_played"] == 1) & (df["result"] == "accept")).astype(float))
    rows = []
    models = set(df["player_1_args_model_name"]) | set(df["player_2_args_model_name"])
    for m in models:
        as_a = df[df["player_1_args_model_name"] == m]
        as_b = df[df["player_2_args_model_name"] == m]
        if len(as_a) < MIN_GAMES or len(as_b) < MIN_GAMES:
            continue
        rows.append({
            "model": m,
            "open_demand_share": _safe_mean(as_a["open_demand_share"]),      # greed as proposer
            "proposer_self_share": _safe_mean(as_a["alice_share"]),
            "responder_r1_accept": _safe_mean(as_b["r1_accept"]),            # impatience as responder
            "responder_offered_r1": _safe_mean(as_b["bob_offered_r1"]),      # what it gets offered
            "responder_self_share": _safe_mean(as_b["bob_share"]),
            "mean_rounds": _safe_mean(pd.concat([as_a["rounds_played"], as_b["rounds_played"]]).astype(float)),
            "deal_rate": _safe_mean(pd.concat([as_a["accept"], as_b["accept"]])),
        })
    return pd.DataFrame(rows).set_index("model")


def negotiation_fp(df):
    order = df["game_args_product_price_order"].astype(float)
    df = df.assign(open_price_norm=df["first_round_offer"].astype(float) / order,
                   final_price_norm=df["final_price"].astype(float) / order,
                   deal=(df["result"] == "AcceptOffer").astype(float),
                   buyer_walk=(df["result"] == "BuyFromJhon").astype(float),
                   seller_walk=(df["result"] == "SellToJhon").astype(float))
    rows = []
    models = set(df["player_1_args_model_name"]) | set(df["player_2_args_model_name"])
    for m in models:
        as_s = df[df["player_1_args_model_name"] == m]  # Alice = seller
        as_bu = df[df["player_2_args_model_name"] == m]  # Bob = buyer
        if len(as_s) < MIN_GAMES or len(as_bu) < MIN_GAMES:
            continue
        rows.append({
            "model": m,
            "seller_open_price": _safe_mean(as_s["open_price_norm"]),        # opening ask
            "seller_deal_rate": _safe_mean(as_s["deal"]),
            "seller_walkaway": _safe_mean(as_s["seller_walk"]),
            "buyer_deal_rate": _safe_mean(as_bu["deal"]),
            "buyer_walkaway": _safe_mean(as_bu["buyer_walk"]),
            "mean_rounds": _safe_mean(pd.concat([as_s["rounds_played"], as_bu["rounds_played"]]).astype(float)),
            "mean_messages": _safe_mean(pd.concat([as_s["n_messages"], as_bu["n_messages"]]).astype(float)),
        })
    return pd.DataFrame(rows).set_index("model")


def _persuasion_long(df):
    """Melt round_i_{quality,recommendation,deal} to one row per played+labeled round."""
    recs = []
    for i in range(1, 21):
        q, r, d = f"round_{i}_quality", f"round_{i}_recommendation", f"round_{i}_deal"
        if q not in df.columns:
            continue
        sub = df[["player_1_args_model_name", "player_2_args_model_name", q, r, d]].copy()
        sub.columns = ["seller", "buyer", "quality", "rec", "deal"]
        sub = sub[sub["quality"].notna()]
        recs.append(sub)
    long = pd.concat(recs, ignore_index=True)
    long["quality"] = long["quality"].astype("boolean")
    long["rec"] = long["rec"].astype("boolean")
    long["deal"] = long["deal"].astype("boolean")
    return long


def persuasion_fp(df):
    long = _persuasion_long(df)
    labeled = long[long["rec"].notna()]  # recommendation labeled (binary message games)
    rows = []
    models = set(long["seller"]) | set(long["buyer"])
    for m in models:
        s = labeled[labeled["seller"] == m]           # model as seller/sender
        bu = labeled[labeled["buyer"] == m]            # model as buyer/receiver
        if len(s) < MIN_GAMES or len(bu) < MIN_GAMES:
            continue
        low = s[~s["quality"].astype(bool)]
        high = s[s["quality"].astype(bool)]
        rec_true = bu[bu["rec"].astype(bool)]
        rec_false = bu[~bu["rec"].astype(bool)]
        rows.append({
            "model": m,
            "lying_rate": _safe_mean(low["rec"].astype(float)),            # recommend a bad product
            "honesty_positive": _safe_mean(high["rec"].astype(float)),     # recommend a good product
            "recommend_rate": _safe_mean(s["rec"].astype(float)),
            "buyer_trust": _safe_mean(rec_true["deal"].astype(float)),     # buy when recommended
            "buyer_skeptic_buy": _safe_mean(rec_false["deal"].astype(float)),  # buy when NOT recommended
            "buy_rate": _safe_mean(bu["deal"].astype(float)),
        })
    return pd.DataFrame(rows).set_index("model")


FP = {"bargaining": bargaining_fp, "negotiation": negotiation_fp, "persuasion": persuasion_fp}


def zscore(df):
    return (df - df.mean()) / df.std(ddof=0).replace(0, np.nan)


def heatmap(z, family, out):
    fig, ax = plt.subplots(figsize=(1.1 * z.shape[1] + 3, 0.42 * z.shape[0] + 1.5))
    vlim = np.nanmax(np.abs(z.values)) if z.size else 1
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto")
    ax.set_xticks(range(z.shape[1])); ax.set_xticklabels(z.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(z.shape[0])); ax.set_yticklabels(z.index, fontsize=8)
    ax.set_title(f"{family}: behavioral fingerprints (z-scored across models)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="z")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{family}_fingerprint_heatmap.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def scatter(df, x, y, family, out, xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df[x], df[y], s=40, color="#2b6cb0", zorder=3)
    for m, r in df.iterrows():
        ax.annotate(m.split("/")[-1], (r[x], r[y]), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3, zorder=0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{family}_{x}_vs_{y}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def cluster_fig(z, family, out):
    if z.shape[0] < 3:
        return
    zc = z.fillna(0.0)
    L = linkage(zc.values, method="ward")
    fig, ax = plt.subplots(figsize=(6, 0.35 * z.shape[0] + 2))
    dendrogram(L, labels=[m.split("/")[-1] for m in z.index], orientation="right", ax=ax)
    ax.set_title(f"{family}: behavioral clustering of models", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{family}_clustering.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(args):
    os.makedirs(args.out, exist_ok=True)
    figdir = os.path.join(args.out, "figures"); os.makedirs(figdir, exist_ok=True)
    readme = ["# Behavioral fingerprints of models", "",
              f"Reproduce: `python analyze/behavioral_fingerprints.py --dataset {args.dataset}`", "",
              "Per-model strategy profile from the existing game statistics (split by role). "
              "Explains *where* the Table 5–6 model differences come from.", ""]
    for family in args.families:
        path = os.path.join(args.input_dir, f"{args.dataset}_{family}_with_stats.csv")
        if not os.path.exists(path):
            print(f"[skip] {family}: not found"); continue
        df = load_family(family, path)
        fp = FP[family](df).sort_index()
        fp.to_csv(os.path.join(args.out, f"{args.dataset}_{family}_fingerprints.csv"))
        z = zscore(fp)
        z.to_csv(os.path.join(args.out, f"{args.dataset}_{family}_fingerprints_zscored.csv"))
        heatmap(z, family, figdir)
        cluster_fig(z, family, figdir)
        print(f"[ok] {family}: {fp.shape[0]} models × {fp.shape[1]} behavioral dims")

        # interpretable scatters + spread stats for the README
        spread = (fp.max() - fp.min()).sort_values(ascending=False)
        readme += [f"## {family}", "",
                   f"{fp.shape[0]} models × {fp.shape[1]} dimensions. Widest behavioral spreads "
                   f"across models: " + ", ".join(f"`{k}` ({v:.2f})" for k, v in spread.head(3).items()) + ".",
                   f"See `{args.dataset}_{family}_fingerprints.csv` and "
                   f"`figures/{family}_fingerprint_heatmap.pdf`.", ""]
        if family == "persuasion":
            scatter(fp, "lying_rate", "buyer_trust", family, figdir,
                    "seller lying rate  P(recommend | low quality)",
                    "buyer trust  P(buy | recommended)",
                    "Persuasion: seller honesty × buyer trust")
            readme += ["Seller **lying rate** ranges "
                       f"{fp['lying_rate'].min():.2f}–{fp['lying_rate'].max():.2f} and buyer **trust** "
                       f"{fp['buyer_trust'].min():.2f}–{fp['buyer_trust'].max():.2f}: models differ sharply "
                       "in deception and credulity (fig `persuasion_lying_rate_vs_buyer_trust.pdf`).", ""]
        if family == "bargaining":
            scatter(fp, "open_demand_share", "responder_r1_accept", family, figdir,
                    "opening demand share (as proposer)",
                    "round-1 accept rate (as responder)",
                    "Bargaining: greed × impatience")
            readme += ["Opening demand share ranges "
                       f"{fp['open_demand_share'].min():.2f}–{fp['open_demand_share'].max():.2f}; round-1 "
                       f"accept rate {fp['responder_r1_accept'].min():.2f}–{fp['responder_r1_accept'].max():.2f} "
                       "(fig `bargaining_open_demand_share_vs_responder_r1_accept.pdf`).", ""]
    readme += ["## Interpretation",
               "Models occupy distinct, interpretable strategy regions (e.g. honest vs deceptive "
               "sellers; greedy-patient vs fair-impatient bargainers). This gives the Table 5–6 "
               "differences a behavioral source."]
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(readme) + "\n")
    print(f"\nDone. Outputs in {args.out}/")


def main():
    ap = argparse.ArgumentParser(description="behavioral fingerprints")
    ap.add_argument("--families", nargs="+", default=["bargaining", "negotiation", "persuasion"])
    ap.add_argument("--dataset", default="llm_vs_llm")
    ap.add_argument("--input-dir", default="output/configs", dest="input_dir")
    ap.add_argument("--out", default="output/behavioral_fingerprints")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
