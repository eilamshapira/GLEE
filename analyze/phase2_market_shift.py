"""
do MARKET-level conclusions change in the new (reasoning) ecosystem?

Two comparisons on efficiency / fairness (the paper's market outcomes), plus
family-specific extras (bargaining rounds-to-agreement; persuasion via gains):

1. OLD vs NEW corpus, config-controlled: OLS  y ~ corpus + game params,
   config-clustered SEs (absorbs the new collection's 40% equilibrium quota).
2. WITHIN the new corpus — market composition: both-thinkers / mixed /
   both-non-thinkers (same controls). Thinker arms = active thinking doses;
   non-thinkers = T0 arms + lite + gpt-4o(-mini) + llama.

Usage: python analyze/phase2_market_shift.py
"""
import os
import sys

import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(__file__))
from interactions_ci import PARAMS_PER_FAMILY, load_family  # noqa: E402

THINKERS = {"g25-flash-t512", "g25-flash-default", "g35-flash-low", "g35-flash-high",
            "g31-pro-low", "g31-pro-high", "gpt-54-mini", "gpt-54-nano", "o3-mini"}
NON = {"g25-flash-t0", "g35-flash-t0", "g25-flash-lite", "gpt-4o", "gpt-4o-mini",
       "llama-33-70b"}
OUTCOMES = {"bargaining": ["efficiency", "fairness", "rounds_played"],
            "negotiation": ["efficiency", "fairness"],
            "persuasion": ["efficiency", "fairness"]}


def controlled(d, fam, y, xcol):
    feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
    dd = d[[y, xcol] + feats].dropna(subset=[y]).copy()
    for c in feats + [xcol]:
        dd[c] = dd[c].astype(str)
    dd["cluster"] = dd[feats].agg("|".join, axis=1)
    feats = [c for c in feats if dd[c].nunique() > 1]
    f = f"Q('{y}') ~ C(Q('{xcol}'))" + "".join(f" + C(Q('{c}'))" for c in feats)
    m = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd["cluster"]})
    out = {}
    for name, coef in m.params.items():
        if name.startswith(f"C(Q('{xcol}'))[T."):
            lvl = name.split("[T.")[1][:-1]
            out[lvl] = (coef, m.bse[name], m.pvalues[name])
    return out, dd.groupby(xcol)[y].agg(["mean", "size"])


def main():
    for fam in ["bargaining", "negotiation", "persuasion"]:
        old = load_family(fam, f"output/configs/llm_vs_llm_{fam}_with_stats.csv")
        new = load_family(fam, f"output/configs/llm_vs_llm_v2_{fam}_with_stats.csv")
        old["corpus"], new["corpus"] = "old", "new"
        pooled = pd.concat([old, new], ignore_index=True)
        print(f"\n===== {fam} =====")
        for y in OUTCOMES[fam]:
            if y not in pooled.columns:
                continue
            eff, raw = controlled(pooled, fam, y, "corpus")
            base = raw.loc["old", "mean"]
            c, se, p = eff.get("old", (None, None, None))
            # Treatment default sorts levels; get 'new' vs old sign robustly
            if "old" in eff:  # baseline was 'new'
                c, se, p = -c, se, p
            elif "new" in eff:
                c, se, p = eff["new"]
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"  {y:14s} old mean {base:7.3f} | new-corpus effect "
                  f"{c:+.3f} (se {se:.3f}){star}")
        # market composition within new
        arms = new.copy()
        arms["a"] = arms.player_1_args_model_name.astype(str)
        arms["b"] = arms.player_2_args_model_name.astype(str)
        arms["mix"] = [
            "both-think" if a in THINKERS and b in THINKERS else
            "both-non" if a in NON and b in NON else "mixed"
            for a, b in zip(arms.a, arms.b)]
        for y in OUTCOMES[fam][:2]:
            if y not in arms.columns:
                continue
            eff, raw = controlled(arms, fam, y, "mix")
            base = raw.loc["both-non", "mean"] if "both-non" in raw.index else float("nan")
            print(f"  [new-market mix] {y}: both-non mean {base:.3f} | " +
                  " | ".join(f"{k} {v[0]:+.3f}{'***' if v[2]<0.001 else '**' if v[2]<0.01 else '*' if v[2]<0.05 else ''}"
                             for k, v in sorted(eff.items())))


if __name__ == "__main__":
    main()
