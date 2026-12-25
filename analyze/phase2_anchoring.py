"""
Anchoring on the equal split: does it weaken with the reasoning budget?

Per-arm OLS of the first-offer share on the SPE share with money controls,
clustered by configuration, on the interior complete-information, no-deadline
games. If reasoning weakens the anchor, the slope rises along the dose ladders.

Usage: python analyze/phase2_anchoring.py
Output: output/two_phase_unified/anchoring_slopes.csv + printed table.
"""
import os
import sys

import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(__file__))
from interactions_ci import load_family  # noqa: E402

ORDER = ["g25-flash-t0", "g25-flash-t512", "g25-flash-default",
         "g35-flash-t0", "g35-flash-low", "g35-flash-high",
         "g31-pro-low", "g31-pro-high",
         "gpt-54-nano", "gpt-54-mini", "o3-mini",
         "gpt-4o", "gpt-4o-mini", "g25-flash-lite", "llama-33-70b"]


def prep(path):
    d = load_family("bargaining", path)
    d = d[(d.game_args_complete_information.astype(str) == "True")]
    mr = d.game_args_max_rounds.astype(float)
    d = d[mr > 90]
    d1 = d.game_args_delta_1.astype(float)
    d2 = d.game_args_delta_2.astype(float)
    d = d[(d1 < 1) & (d2 < 1)].copy()
    d["spe"] = (1 - d2.loc[d.index]) / (1 - d1.loc[d.index] * d2.loc[d.index])
    d["offer"] = d.first_round_offer_alice_gain / d.game_args_money_to_divide.astype(float)
    d["arm"] = d.player_1_args_model_name.map(lambda s: str(s).split("/")[-1])
    d["money"] = d.game_args_money_to_divide.astype(str)
    d = d.dropna(subset=["offer", "spe"])
    return d[(d.offer >= 0) & (d.offer <= 1)]


def slopes(d):
    rows = []
    for arm, g in d.groupby("arm"):
        if len(g) < 30:
            continue
        m = smf.ols("offer ~ spe + C(money)", data=g).fit(
            cov_type="cluster", cov_kwds={"groups": g[["spe", "money"]].astype(str).agg("|".join, axis=1)})
        rows.append({"arm": arm, "slope": m.params["spe"], "se": m.bse["spe"],
                     "n": len(g), "mean_offer": g.offer.mean()})
    return pd.DataFrame(rows)


def main():
    new = slopes(prep("output/configs/llm_vs_llm_v2_bargaining_with_stats.csv"))
    new["corpus"] = "new"
    old = slopes(prep("output/configs/llm_vs_llm_bargaining_with_stats.csv"))
    old["corpus"] = "old"
    out = pd.concat([new, old], ignore_index=True)
    os.makedirs("output/two_phase_unified", exist_ok=True)
    out.round(3).to_csv("output/two_phase_unified/anchoring_slopes.csv", index=False)
    n = new.set_index("arm").reindex([a for a in ORDER if a in set(new.arm)])
    print("anchoring slope (offer_share ~ SPE_share; 1.0 = full theory-tracking, 0 = hard 50-50 anchor)")
    for arm, r in n.iterrows():
        print(f"  {arm:18s} slope {r.slope:+.2f} ±{1.96*r.se:.2f}  (n={int(r.n)}, mean offer {r.mean_offer:.2f})")
    print("\nold-corpus references:")
    for _, r in old.sort_values("slope", ascending=False).head(3).iterrows():
        print(f"  {r.arm:30s} {r.slope:+.2f} ±{1.96*r.se:.2f}")
    print(f"  old overall pooled slope: {slopes(prep('output/configs/llm_vs_llm_bargaining_with_stats.csv').assign(arm='ALL')).slope.iloc[0]:+.2f}")


if __name__ == "__main__":
    main()
