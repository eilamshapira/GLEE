"""Unified Human agent: merge both human cohorts (human + human-phase2; 3,405 + 1,719
games) into one focal agent "Human" in the pooled self-gain regression of
unified_paper_tables.py (same spec: focal + opponent FE, config controls,
config-clustered SEs, reference gpt-4o). 25 agents per column.
Optional --configs restricts all corpora to the configurations of the
Phase-1 human experiment.
Outputs: output/unified_human/item1/
"""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from unified_paper_tables import load_pool, fit_agents  # noqa: E402
from interactions_ci import PARAMS_PER_FAMILY  # noqa: E402

RK = chr(114)+chr(97)+chr(110)+chr(107)
OUT = "output/unified_human/item1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--restrict-human-configs", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = []
    for fam in ["bargaining", "negotiation", "persuasion"]:
        d = load_pool(fam)
        hm = d.corpus.isin(["human", "comp"])
        print(fam, "human agents before merge:", sorted(set(d.loc[hm, "f1"]) | set(d.loc[hm, "f2"]))[:6])
        for col in ["f1", "f2"]:
            d.loc[d[col].isin(["human", "human-phase2"]), col] = "Human"
        if a.restrict_human_configs:
            feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
            key = d[feats].astype(str).agg("|".join, axis=1)
            keep = set(key[d.corpus == "human"])
            print(f"  {fam}: phase-1 human configs = {len(keep)}")
            d = d[key.isin(keep)]
        print(f"  {fam}: rows by corpus", d.corpus.value_counts().to_dict())
        for role in ["alice", "bob"]:
            res.append(fit_agents(fam, d, role))
    T = pd.concat(res, ignore_index=True)
    T["of"] = T.groupby(["family", "role"]).agent.transform("size")
    T["lo"] = T.coef - 1.96 * T.se
    T["hi"] = T.coef + 1.96 * T.se
    fn = "unified_table6_human_restricted.csv" if a.restrict_human_configs else "unified_table6_human.csv"
    T.round(3).to_csv(f"{OUT}/{fn}", index=False)
    for _, r in T[T.agent.isin(["Human", "o3-mini", "gemini-1.5-flash", "gpt-54-nano"])].iterrows():
        print(f"{r.family:12s} {r.role:5s} {r.agent:18s} {r.coef:+6.2f} [{r.lo:+.2f},{r.hi:+.2f}] rank {r.loc[RK]}/{r.of} n={r.n}")


if __name__ == "__main__":
    main()
