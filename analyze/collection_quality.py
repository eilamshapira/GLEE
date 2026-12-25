"""Collection quality of the released data (Appendix B).

  completion   scheduled vs completed Phase-2 games, and incomplete games per arm and
               role, from the pre-committed schedule and the released games
  retries      share of Phase-2 turns that needed another attempt, per arm
  outside      how often the outside option ends a negotiation game, LLMs and humans
  filter       refit of the negotiation parameter effects without the consistency
               filter (games with more messages than decisions)

Usage:   python analyze/collection_quality.py --release DATASET_DIR [--schedule FILE]
Outputs: output/collection_quality/*.csv and summary.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import unified_paper_tables as upt  # noqa: E402

FAMILIES = ("bargaining", "negotiation", "persuasion")
OUTSIDE = {"SellToJhon", "BuyFromJhon"}  # stored labels of the outside option
OUT = "output/collection_quality"


def games(release, dataset, family, columns=None):
    return pd.read_parquet(f"{release}/data/{dataset}/{family}/games.parquet", columns=columns)


def completion(release, schedule):
    done = set()
    for f in FAMILIES:
        done |= set(games(release, "llm_vs_llm_v2", f, ["game_uid"]).game_uid)
    s = pd.read_csv(schedule)
    s["missing"] = ~s.game_uid.isin(done)
    rows = []
    for role in ("alice", "bob"):
        t = s.groupby(["family", role]).missing.agg(["size", "sum"]).reset_index()
        rows.append(t.rename(columns={role: "arm", "size": "scheduled", "sum": "incomplete"}).assign(role=role))
    t = pd.concat(rows)
    both = []
    for (fam, arm), g in t.groupby(["family", "arm"]):
        x = s[(s.family == fam) & ((s.alice == arm) | (s.bob == arm))]
        both.append(dict(family=fam, arm=arm, role="either", scheduled=len(x), incomplete=int(x.missing.sum())))
    t = pd.concat([t, pd.DataFrame(both)])
    t["pct_incomplete"] = 100 * t.incomplete / t.scheduled
    return t.sort_values("pct_incomplete", ascending=False), len(s), int(s.missing.sum())


def retries(release):
    rows = []
    for f in FAMILIES:
        c = pd.read_parquet(f"{release}/data/llm_vs_llm_v2/{f}/calls.parquet",
                            columns=["game_id", "player", "attempt", "status"])
        g = games(release, "llm_vs_llm_v2", f, ["game_id", "alice_arm", "bob_arm"]).set_index("game_id")
        c["arm"] = np.where(c.player == 1, c.game_id.map(g.alice_arm), c.game_id.map(g.bob_arm))
        rows.append(c.groupby("arm").agg(calls=("attempt", "size"), turns=("attempt", lambda a: int((a == 0).sum())),
                                         retry_calls=("attempt", lambda a: int((a > 0).sum())),
                                         retried_turns=("attempt", lambda a: int((a == 1).sum()))).reset_index()
                    .assign(family=f))
    t = pd.concat(rows)
    total = t.groupby("arm")[["calls", "turns", "retry_calls", "retried_turns"]].sum().reset_index().assign(family="all")
    t = pd.concat([t, total])
    t["pct_retry_calls"] = 100 * t.retry_calls / t.calls
    t["pct_retried_turns"] = 100 * t.retried_turns / t.turns
    return t


def outside_option(release):
    rows = []
    for d in ("llm_vs_llm", "llm_vs_llm_v2", "human_vs_llm", "human_vs_llm_v2"):
        g = games(release, d, "negotiation", ["result", "in_paper_analysis"])
        g = g[g.in_paper_analysis]
        rows.append(dict(dataset=d, games=len(g), outside_option=int(g.result.isin(OUTSIDE).sum())))
    t = pd.DataFrame(rows)
    for name, sel in (("all LLM vs LLM", t.dataset.str.startswith("llm")), ("all human vs LLM", t.dataset.str.startswith("human"))):
        x = t[sel & t.dataset.str.contains("_vs_")]
        t.loc[len(t)] = [name, x.games.sum(), x.outside_option.sum()]
    t["pct"] = 100 * t.outside_option / t.games
    return t


def with_stats_unfiltered(release, dataset="llm_vs_llm_v2"):
    """The negotiation table of prepare_data.py, keeping the games the filter drops."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from prepare_data import with_stats

    g = games(release, dataset, "negotiation")
    return with_stats(g.assign(in_paper_analysis=True), dataset)


def filter_refit(release):
    """Tables of unified_paper_tables.py for negotiation, with and without the Phase-2 filter."""
    path = f"{OUT}/llm_vs_llm_v2_negotiation_unfiltered.csv"
    with_stats_unfiltered(release).to_csv(path, index=False)
    kept = upt.load_pool("negotiation")
    new = upt.load_family("negotiation", path)
    new["corpus"] = "new"
    for k in (1, 2):
        new[f"f{k}"] = new[f"player_{k}_args_model_name"]
    unfiltered = pd.concat([kept[kept.corpus != "new"], new], ignore_index=True)
    fits = []
    for d in (kept, unfiltered):
        agents = pd.concat([upt.fit_agents("negotiation", d, r) for r in ("alice", "bob")])
        params = upt.fit_params("negotiation", d[d.corpus.isin(["old", "new"])])
        fits.append((agents.set_index(["role", "agent"]).coef, params.set_index(["metric", "param"])))
    (a0, p0), (a1, p1) = fits
    t = p0[["coef_pooled", "p"]].join(p1[["coef_pooled", "p"]], rsuffix="_unfiltered")
    t["significance_changes"] = (t.p < 0.05) != (t.p_unfiltered < 0.05)
    agents = pd.concat([a0.rename("coef"), a1.rename("coef_unfiltered")], axis=1)
    return t, agents


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, help="local copy of the dataset")
    ap.add_argument("--schedule", default="analyze/phase2_schedule.csv.gz")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    comp, n, missing = completion(a.release, a.schedule)
    comp.to_csv(f"{OUT}/completion_by_arm.csv", index=False)
    ret = retries(a.release)
    ret.to_csv(f"{OUT}/retries_by_arm.csv", index=False)
    out = outside_option(a.release)
    out.to_csv(f"{OUT}/outside_option.csv", index=False)
    params, agents = filter_refit(a.release)
    params.to_csv(f"{OUT}/filter_refit_parameters.csv")
    agents.to_csv(f"{OUT}/filter_refit_agents.csv")
    summary = dict(scheduled=n, completed=n - missing, incomplete=missing,
                   filter_refit=dict(
                       parameter_effects=len(params),
                       significance_changes=int(params.significance_changes.sum()),
                       max_parameter_shift_pp=float((params.coef_pooled - params.coef_pooled_unfiltered).abs().max()),
                       max_agent_shift_pp=float((agents.coef - agents.coef_unfiltered).abs().max())))
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    print(summary)
    print(comp.head(8).to_string(index=False))
    print(ret[ret.family == "all"].sort_values("pct_retry_calls").to_string(index=False))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
