"""Self-play vs cross-play, every family: raw means and the adjusted contrast
(metric ~ self + Alice FE + Bob FE + all game parameters, configuration-clustered SEs),
pooled Phase 1 + Phase 2 LLM games.

Usage:  python analyze/selfplay.py
Output: output/selfplay/selfplay.json"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd, statsmodels.formula.api as smf
from pair_heatmaps import load_pooled, P1_COL, P2_COL
from interactions_ci import PARAMS_PER_FAMILY
res = {}
for fam in ["bargaining", "negotiation", "persuasion"]:
    d = load_pooled(fam); d["self"] = (d[P1_COL] == d[P2_COL]).astype(int)
    feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
    for c in feats: d[c] = d[c].astype(str)
    feats = [c for c in feats if d[c].nunique() > 1]
    d["cluster"] = d[feats].agg("|".join, axis=1); d["a"], d["b"] = d[P1_COL], d[P2_COL]
    for y in ["efficiency", "fairness"]:
        dy = d.dropna(subset=[y])
        raw = dy.groupby("self")[y].mean()
        m = smf.ols(f"{y} ~ self + C(a) + C(b) + " + " + ".join(f"C(Q('{c}'))" for c in feats), data=dy).fit(
            cov_type="cluster", cov_kwds={"groups": dy["cluster"]})
        ci = m.conf_int().loc["self"] * 100
        r = dict(self_mean=float(raw[1]), cross_mean=float(raw[0]), adj_pp=100 * float(m.params["self"]),
                 lo=float(ci[0]), hi=float(ci[1]), p=float(m.pvalues["self"]), n_self=int(dy.self.sum()), n=len(dy),
                 clusters=int(dy.cluster.nunique()))
        res[f"{fam}/{y}"] = r
        print(f"{fam:11s} {y:10s} self {r['self_mean']:.4f} cross {r['cross_mean']:.4f} adj {r['adj_pp']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] p={r['p']:.3g} n_self={r['n_self']} n={r['n']}")
os.makedirs("output/selfplay", exist_ok=True)
json.dump(res, open("output/selfplay/selfplay.json", "w"), indent=1)
