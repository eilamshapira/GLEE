"""Bargaining-fairness robustness checks reported in the text and in Appendix C.

 (1) Phase-2 minus Phase-1 adjusted difference, with CI, p, n and clusters;
 (2) market-composition contrast within Phase 2 (both reasoning / mixed vs neither),
     overall and in the complete-information, no-deadline cell;
 (3) fractional-logit average marginal effect vs OLS for the effect of complete information.

Usage:   python analyze/fairness_robustness.py
Outputs: output/fairness_robustness/{claims.json,mix_cell_means.csv}
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
out = "output/fairness_robustness"
os.makedirs(out, exist_ok=True)
import numpy as np, pandas as pd
import statsmodels.formula.api as smf, statsmodels.api as sm
from interactions_ci import PARAMS_PER_FAMILY, load_family
from phase2_market_shift import THINKERS, NON
from unified_paper_tables import load_pool
fam = "bargaining"; res = {}

def fit(dd, y, x, feats):
    dd = dd.copy()
    for c in feats + [x]:
        dd[c] = dd[c].astype(str)
    dd["cluster"] = dd[feats].agg("|".join, axis=1)
    use = [c for c in feats if dd[c].nunique() > 1]
    f = f"Q('{y}') ~ C(Q('{x}'))" + "".join(f" + C(Q('{c}'))" for c in use)
    m = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd["cluster"]})
    o = {}
    for name in m.params.index:
        if name.startswith(f"C(Q('{x}'))[T."):
            lv = name.split("[T.")[1][:-1]; ci = m.conf_int().loc[name]
            o[lv] = dict(coef=100*m.params[name], se=100*m.bse[name], lo=100*ci[0], hi=100*ci[1],
                         p=float(m.pvalues[name]))
    o["_n"] = int(len(dd)); o["_clusters"] = int(dd.cluster.nunique())
    o["_means"] = dd.groupby(x)[y].mean().mul(100).round(3).to_dict()
    o["_sizes"] = dd.groupby(x).size().to_dict()
    return o

feats = [c for c in PARAMS_PER_FAMILY[fam]]
old = load_family(fam, f"output/configs/llm_vs_llm_{fam}_with_stats.csv")
new = load_family(fam, f"output/configs/llm_vs_llm_v2_{fam}_with_stats.csv")
old["corpus"], new["corpus"] = "a_old", "b_new"
pooled = pd.concat([old, new], ignore_index=True)
feats = [c for c in feats if c in pooled.columns]
for y in ["fairness", "efficiency", "rounds_played"]:
    res[f"phase_shift_{y}"] = fit(pooled[[y, "corpus"] + feats].dropna(subset=[y]), y, "corpus", feats)
new["a"], new["b"] = new.player_1_args_model_name.astype(str), new.player_2_args_model_name.astype(str)
new["mix"] = ["both-think" if a in THINKERS and b in THINKERS else "both-non" if a in NON and b in NON else "mixed"
              for a, b in zip(new.a, new.b)]
for y in ["fairness", "efficiency"]:
    res[f"mix_all_{y}"] = fit(new[[y, "mix"] + feats], y, "mix", feats)
ciinf = new[(new.game_args_complete_information.astype(str) == "True") &
            (new.game_args_max_rounds.astype(float) >= 99)]
res["mix_ci_inf_fairness"] = fit(ciinf[["fairness", "mix"] + feats], "fairness", "mix", feats)
# raw cell means by mix x market cell 
new["cell"] = ("CI=" + new.game_args_complete_information.astype(str) + "_MA=" + new.game_args_messages_allowed.astype(str)
               + "_T=" + new.game_args_max_rounds.astype(str))
cm = new.groupby(["cell", "mix"]).fairness.agg(["mean", "size"]).reset_index()
cm.to_csv(f"{out}/mix_cell_means.csv", index=False)
cellfits = {}
for cell, sub in new.groupby("cell"):
    cellfits[cell] = fit(sub[["fairness", "mix"] + feats], "fairness", "mix", feats)
res["mix_by_cell_fairness"] = cellfits
# old-vs-new by cell (where is the largest Phase-2 decline?)
pooled["cell"] = ("CI=" + pooled.game_args_complete_information.astype(str) + "_MA=" + pooled.game_args_messages_allowed.astype(str)
                  + "_T=" + pooled.game_args_max_rounds.astype(str))
res["phase_shift_by_cell_fairness"] = {c: fit(s[["fairness", "corpus"] + feats], "fairness", "corpus", feats)
                                        for c, s in pooled.groupby("cell")}
# (3) fractional logit vs OLS, Table-5 pooled spec (focal + opponent FE, all params, config clusters)
d = load_pool(fam, include_human=False)
dd = d[["fairness", "f1", "f2"] + feats].dropna(subset=["fairness"]).copy()
for c in feats:
    dd[c] = dd[c].astype(str)
dd["cluster"] = dd[feats].agg("|".join, axis=1)
use = [c for c in feats if dd[c].nunique() > 1]
rhs = " + ".join(["C(f1)", "C(f2)"] + [f"C(Q('{c}'))" for c in use])
ols = smf.ols(f"fairness ~ {rhs}", data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd["cluster"]})
ci_name = [n for n in ols.params.index if "complete_information" in n][0]
glm = smf.glm(f"fairness ~ {rhs}", data=dd, family=sm.families.Binomial()).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["cluster"])[0]})
lvl = ci_name.split("[T.")[1][:-1]; other = [v for v in dd.game_args_complete_information.unique() if v != lvl][0]
d1, d0 = dd.copy(), dd.copy(); d1["game_args_complete_information"] = lvl; d0["game_args_complete_information"] = other
ame = float((glm.predict(d1) - glm.predict(d0)).mean())
res["frac_logit"] = dict(term=ci_name, ols_pp=100*ols.params[ci_name], ols_se=100*ols.bse[ci_name],
                         ols_p=float(ols.pvalues[ci_name]), frac_logit_ame_pp=100*ame, n=int(len(dd)),
                         clusters=int(dd.cluster.nunique()), ratio=ame/ols.params[ci_name])
json.dump(res, open(f"{out}/claims.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if not k.startswith(("mix_by_cell", "phase_shift_by_cell"))}, indent=1, default=float))
