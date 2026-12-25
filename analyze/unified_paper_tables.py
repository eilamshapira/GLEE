"""
Unified paper tables on one pool: Phase 1, Phase 2 and the human games.

Identification: focal + opponent fixed effects. Bridge models are one
dummy across corpora; humans are just another focal agent whose opponent FE —
gemini-1.5-flash — is shared with the old corpus, which places them on the same axis.

The Phase-2 human cohort enters the same way as a fourth
corpus ("comp", agent ``human-phase2``): its opponent FEs are the 13 Phase-2 arm
ids, shared with the "new" corpus (prepare_data.py sets the naming), so both human populations sit on one axis with the 24 LLM arms.

Outputs (output/two_phase_unified/ + printed):
  unified_table6.csv  — 26 agents (13 old + 11 new-only + bridges merged +
                        human + human-phase2) per family x role: coef vs gpt-4o,
                        se, n, rank.
  unified_table5.csv  — parameter effects on the pooled LLM corpus (focal+opp FE),
                        with per-generation signs and a stability flag.

Usage: python analyze/unified_paper_tables.py
"""
import os
import sys

import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(__file__))
from interactions_ci import PARAMS_PER_FAMILY, load_family  # noqa: E402

OLDB = {"o3-mini": "o3-mini", "gpt-4o": "gpt-4o", "gpt-4o-mini": "gpt-4o-mini",
        "llama-3.3-70b-instruct-maas": "llama-33-70b"}
BASE = "gpt-4o"


def canon(name, corpus):
    s = str(name).split("/")[-1]
    return OLDB.get(s, s) if corpus == "old" else s


def load_pool(fam, include_human=True):
    frames = []
    for corpus, path in [("old", f"output/configs/llm_vs_llm_{fam}_with_stats.csv"),
                         ("new", f"output/configs/llm_vs_llm_v2_{fam}_with_stats.csv")]:
        d = load_family(fam, path)
        d["corpus"] = corpus
        frames.append(d)
    if include_human:
        for corpus, path in [("human", f"output/configs/human_vs_llm_{fam}_with_stats.csv"),
                             ("comp", f"output/configs/human_vs_llm_v2_{fam}_with_stats.csv")]:
            try:
                h = load_family(fam, path)
                h["corpus"] = corpus
                frames.append(h)
            except Exception as e:
                print(f"  (no {corpus} human data for {fam}: {e})")
    d = pd.concat(frames, ignore_index=True)
    d["f1"] = [canon(m, c) for m, c in zip(d.player_1_args_model_name, d.corpus)]
    d["f2"] = [canon(m, c) for m, c in zip(d.player_2_args_model_name, d.corpus)]
    return d


def fit_agents(fam, d, role):
    metric = f"{role}_self_gain"
    mcol, ocol = ("f1", "f2") if role == "alice" else ("f2", "f1")
    feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
    dd = d[[metric, mcol, ocol] + feats].dropna(subset=[metric]).copy()
    dd = dd.rename(columns={mcol: "focal", ocol: "opp"})
    for c in feats:
        dd[c] = dd[c].astype(str)
    dd["cluster"] = dd[feats].agg("|".join, axis=1)
    terms = " + ".join([f"C(focal, Treatment('{BASE}'))", f"C(opp, Treatment('{BASE}'))"] +
                       [f"C(Q('{c}'))" for c in feats if dd[c].nunique() > 1])
    m = smf.ols(f"Q('{metric}') ~ {terms}", data=dd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["cluster"]})
    pre = f"C(focal, Treatment('{BASE}'))[T."
    rows = [{"agent": BASE, "coef": 0.0, "se": 0.0, "n": int((dd.focal == BASE).sum())}]
    for name, coef in m.params.items():
        if name.startswith(pre):
            ag = name[len(pre):-1]
            rows.append({"agent": ag, "coef": coef * 100, "se": m.bse[name] * 100,
                         "n": int((dd.focal == ag).sum())})
    r = pd.DataFrame(rows)
    r["rank"] = r.coef.rank(ascending=False).astype(int)
    r.insert(0, "role", role)
    r.insert(0, "family", fam)
    return r.sort_values("coef", ascending=False)


def fit_params(fam, d):
    """Parameter effects on the pooled LLM corpus with focal+opp FE, plus
    per-generation signs -> stability flag."""
    out = []
    feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
    for metric in ["efficiency", "fairness", "alice_self_gain", "bob_self_gain"]:
        if metric not in d.columns:
            continue
        fits = {}
        for label, sub in [("pooled", d), ("old", d[d.corpus == "old"]), ("new", d[d.corpus == "new"])]:
            dd = sub[[metric, "f1", "f2"] + feats].dropna(subset=[metric]).copy()
            for c in feats:
                dd[c] = dd[c].astype(str)
            dd["cluster"] = dd[feats].agg("|".join, axis=1)
            use = [c for c in feats if dd[c].nunique() > 1]
            terms = " + ".join(["C(f1)", "C(f2)"] + [f"C(Q('{c}'))" for c in use])
            fits[label] = smf.ols(f"Q('{metric}') ~ {terms}", data=dd).fit(
                cov_type="cluster", cov_kwds={"groups": dd["cluster"]})
        mp = fits["pooled"]
        for name, coef in mp.params.items():
            if name.startswith("C(Q('game_args_"):
                so, sn = fits["old"].params.get(name), fits["new"].params.get(name)
                po, pn = fits["old"].pvalues.get(name), fits["new"].pvalues.get(name)
                stable = (so is not None and sn is not None and
                          (so * sn > 0 or po > 0.05 or pn > 0.05))
                out.append({"family": fam, "metric": metric,
                            "param": name.split("game_args_")[1].replace("'))[T.", "="). rstrip("]"),
                            "coef_pooled": coef * 100, "se": mp.bse[name] * 100,
                            "p": mp.pvalues[name],
                            "coef_old": (so or 0) * 100, "coef_new": (sn or 0) * 100,
                            "stable_sign": bool(stable)})
    return pd.DataFrame(out)


def main():
    os.makedirs("output/two_phase_unified", exist_ok=True)
    t6, t5 = [], []
    for fam in ["bargaining", "negotiation", "persuasion"]:
        d = load_pool(fam)
        for role in ["alice", "bob"]:
            t6.append(fit_agents(fam, d, role))
        t5.append(fit_params(fam, d[~d.corpus.isin(["human", "comp"])]))
        print(f"{fam}: pooled rows {len(d)} (old {sum(d.corpus=='old')}, new {sum(d.corpus=='new')}, "
              f"human {sum(d.corpus=='human')}, comp {sum(d.corpus=='comp')})")
    T6 = pd.concat(t6, ignore_index=True)
    T5 = pd.concat(t5, ignore_index=True)
    T6.round(2).to_csv("output/two_phase_unified/unified_table6.csv", index=False)
    T5.round(3).to_csv("output/two_phase_unified/unified_table5.csv", index=False)
    n_agents = T6.groupby(["family", "role"]).agent.transform("size")
    T6["of"] = n_agents
    print("\n=== HUMAN positions on the unified axis ===")
    for _, r in T6[T6.agent.isin(["human", "human-phase2"])].sort_values(
            ["family", "role", "agent"]).iterrows():
        print(f"  {r.family:12s} {r.role:5s} {r.agent:10s}: rank {int(r['rank'])}/{int(r.of)}  "
              f"coef {r.coef:+.1f} ±{1.96*r.se:.1f} (n={int(r.n)})")
    ns = T5[~T5.stable_sign]
    print(f"\nTable-5 pooled: {len(T5)} effects, unstable-sign flagged: {len(ns)}")
    for _, r in ns.iterrows():
        print(f"  ⚠ {r.family}/{r.metric}: {r.param} (old {r.coef_old:+.2f} vs new {r.coef_new:+.2f})")


if __name__ == "__main__":
    main()
