"""Table market (paper Table table:market) on the pooled two-phase LLM corpus.

Market-defining parameters are merged into one categorical 'market' cell
(bargaining/negotiation: CI x MA x horizon; persuasion: seller-knows-CI x
message type x myopic buyer), exactly as ML.py --merge_features market does.
Each family x metric (efficiency, fairness) regression:
    metric ~ C(market, ref=code baseline) + remaining game parameters
             + C(f1) + C(f2)              [Alice / Bob agent fixed effects]
OLS, SEs clustered by full configuration (all game-parameter columns), as in
unified_paper_tables.py / interactions_ci.py. Coefficients x100 = pp.

Corpora: 'pooled' = Phase-1 (llm_vs_llm) + Phase-2 (llm_vs_llm_v2) LLM games
(the same pool as unified_table5.csv; human games excluded). '--validate'
additionally refits on Phase-1 alone with iid SEs (the original ML.py spec)
and, for negotiation, with the original published reference
CI=False_MA=False_MR=1.0, to compare with the published table.

Outputs: output/market_table_pooled/{market_cells.csv, validation_phase1.csv, fdr.txt}
Usage: python analyze/market_table_pooled.py [--validate]
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(__file__))
from interactions_ci import PARAMS_PER_FAMILY  # noqa: E402
from unified_paper_tables import load_pool  # noqa: E402

OUT = "output/market_table_pooled"
MARKET_COLS = {
    "persuasion": ["game_args_is_seller_know_cv", "game_args_seller_message_type", "game_args_is_myopic"],
    "negotiation": ["game_args_complete_information", "game_args_messages_allowed", "game_args_max_rounds"],
    "bargaining": ["game_args_complete_information", "game_args_messages_allowed", "game_args_max_rounds"],
}
REF = {"persuasion": "CI=True_MA=binary_MYOPIC=False",
       "negotiation": "CI=True_MA=False_MR=1.0",
       "bargaining": "CI=True_MA=False_MR=inf"}
ORIG_REF = dict(REF, negotiation="CI=False_MA=False_MR=1.0")


def market_string(d, fam):
    a, b, c = MARKET_COLS[fam]
    tag = "MYOPIC" if fam == "persuasion" else "MR"
    return ("CI=" + d[a].astype(str) + "_MA=" + d[b].astype(str) + f"_{tag}=" + d[c].astype(str))


def fit(d, fam, metric, ref, clustered=True):
    feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
    dd = d[[metric, "f1", "f2"] + feats].dropna(subset=[metric]).copy()
    for c in feats:
        dd[c] = dd[c].astype(str)
    dd["market"] = market_string(dd, fam)
    dd["cluster"] = dd[feats].agg("|".join, axis=1)
    other = [c for c in feats if c not in MARKET_COLS[fam] and dd[c].nunique() > 1]
    assert ref in set(dd.market), (fam, ref, sorted(set(dd.market)))
    terms = " + ".join([f"C(market, Treatment({ref!r}))", "C(f1)", "C(f2)"] +
                       [f"C(Q('{c}'))" for c in other])
    m = smf.ols(f"Q('{metric}') ~ {terms}", data=dd)
    m = m.fit(cov_type="cluster", cov_kwds={"groups": dd["cluster"]}) if clustered else m.fit()
    pre = f"C(market, Treatment({ref!r}))[T."
    rows = [{"family": fam, "metric": metric, "market": ref, "coef": 0.0, "se": 0.0, "p": np.nan,
             "n": int((dd.market == ref).sum()), "ref": True}]
    for name in m.params.index:
        if name.startswith(pre):
            mk = name[len(pre):-1]
            rows.append({"family": fam, "metric": metric, "market": mk,
                         "coef": m.params[name] * 100, "se": m.bse[name] * 100,
                         "p": m.pvalues[name], "n": int((dd.market == mk).sum()), "ref": False})
    return pd.DataFrame(rows), len(dd), dd.cluster.nunique()


def bh(p, q=0.05):
    p = np.asarray(p)
    o = np.argsort(p)
    n = len(p)
    thr = q * (np.arange(1, n + 1)) / n
    ok = p[o] <= thr
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    res = np.zeros(n, bool)
    res[o[:k]] = True
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    validate = "--validate" in sys.argv
    cells, val, log = [], [], []
    for fam in ["bargaining", "negotiation", "persuasion"]:
        d = load_pool(fam, include_human=False)
        for metric in ["efficiency", "fairness"]:
            r, n, k = fit(d, fam, metric, REF[fam])
            r["n_games"], r["n_clusters"] = n, k
            cells.append(r)
            log.append(f"{fam}/{metric}: pooled n={n} (old {sum(d.dropna(subset=[metric]).corpus=='old')}, new {sum(d.dropna(subset=[metric]).corpus=='new')}), clusters={k}")
            if validate:
                old = d[d.corpus == "old"]
                v, _, _ = fit(old, fam, metric, ORIG_REF[fam], clustered=False)
                val.append(v)
    T = pd.concat(cells, ignore_index=True)
    T.to_csv(f"{OUT}/market_cells.csv", index=False)
    est = T[~T.ref]
    sig = est.p < 0.05
    keep = bh(est.p.values)
    txt = (f"cells (non-ref) = {len(est)}; significant at .05 = {int(sig.sum())}; "
           f"survive BH q=.05 = {int(keep.sum())}; lost = {int((sig.values & ~keep).sum())}\n")
    for fam in ["bargaining", "negotiation", "persuasion"]:
        msk = (est.family == fam).values
        txt += f"  {fam}: sig {int(sig.values[msk].sum())}/{int(msk.sum())}, BH {int(keep[msk].sum())}\n"
    open(f"{OUT}/fdr.txt", "w").write(txt + "\n".join(log) + "\n")
    print(txt)
    print("\n".join(log))
    if validate:
        pd.concat(val, ignore_index=True).to_csv(f"{OUT}/validation_phase1.csv", index=False)


if __name__ == "__main__":
    main()
