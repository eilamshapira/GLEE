"""Behavior of the human participants (Section 4.5), both cohorts pooled into one agent.

  recommendations  P(recommend buy | low quality) in structured persuasion games,
                   human vs every LLM agent; free-text false-quality-claim rate
                   from the message-judge labels.
  acceptance       acceptance curves against the SPE reservation, humans pooled.
  equilibrium      human proposers and responders vs the Rubinstein SPE, and the
                   human gap against reasoning opponents.
  anchoring        decomposition of the opening-claim / final-share correlation.

Run first: equilibrium.py for the four datasets, human_anchoring.py, extract_all_messages.py
for the two human datasets, and text_corpus_aggregate.py --prefix phase2_.

Usage:   python analyze/human_behavior.py [--boot 500]
Outputs: output/unified_human/behavior/
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(__file__))
from interactions_ci import PARAMS_PER_FAMILY, load_family  # noqa: E402
import adherence_payoff_gap as X  # noqa: E402

OUT = "output/unified_human/behavior"
CFG = "output/configs"
EQ = "output/equilibrium"
TEXT = "output/text_analysis"
LABELS = "analyze/judge_labels"
# human_vs_llm_v2_gap.py two-class split (t512 folded into "little or none")
THINKING = {"g25-flash-default", "g31-pro-high", "g31-pro-low", "g35-flash-high",
            "g35-flash-low", "gpt-54-mini", "gpt-54-nano", "o3-mini"}
OLDB = {"o3-mini": "o3-mini", "gpt-4o": "gpt-4o", "gpt-4o-mini": "gpt-4o-mini",
        "llama-3.3-70b-instruct-maas": "llama-33-70b"}


def is_human(s):
    return pd.Series(s).astype(str).str.startswith("human").values


def canon(name, tag):
    s = str(name).split("/")[-1]
    if s.startswith("human"):
        return "Human"
    return OLDB.get(s, s) if tag == "llm_vs_llm" else s


# --------------------------------------------------------------------------- #
# Recommendations
def recommendations():
    out = {}
    frames = []
    for tag in ["llm_vs_llm", "llm_vs_llm_v2", "human_vs_llm", "human_vs_llm_v2"]:
        d = pd.read_csv(f"{CFG}/{tag}_persuasion_with_stats.csv", low_memory=False)
        d = d[d.game_args_seller_message_type == "binary"]
        recs = []
        for i in range(1, 21):
            q, r = f"round_{i}_quality", f"round_{i}_recommendation"
            if q not in d.columns:
                continue
            s = d[["game_id", "player_1_args_model_name", q, r]].copy()
            s.columns = ["game_id", "seller", "quality", "rec"]
            recs.append(s[s.quality.notna() & s.rec.notna()])
        L = pd.concat(recs, ignore_index=True)
        L["quality"] = L.quality.astype(str).str.lower().isin(["true", "1", "1.0", "high"])
        L["rec"] = L.rec.astype(str).str.lower().isin(["true", "1", "1.0"])
        L["agent"] = [canon(m, tag) for m in L.seller]
        L["wave"] = tag
        frames.append(L)
    L = pd.concat(frames, ignore_index=True)
    low = L[~L.quality]
    hum = low[low.agent == "Human"]
    wave = (hum.groupby("wave").agg(n_low_rounds=("rec", "size"), n_games=("game_id", "nunique"),
                                    p_rec_low=("rec", "mean")).reset_index())
    allh = L[L.agent == "Human"]
    wave = wave.merge(allh.groupby("wave").game_id.nunique().rename("n_structured_games_as_seller")
                      .reset_index(), on="wave")
    # game-clustered bootstrap CI for pooled human
    g = hum.groupby("game_id").rec.agg(["sum", "size"])
    rng = np.random.default_rng(3)
    bs = []
    for _ in range(2000):
        s = g.iloc[rng.integers(0, len(g), len(g))]
        bs.append(s["sum"].sum() / s["size"].sum())
    tab = (low.groupby("agent").agg(p_rec_low=("rec", "mean"), n_low_rounds=("rec", "size"),
                                    n_games=("game_id", "nunique"))
           .reset_index().sort_values("p_rec_low", ascending=False))
    tab["rank_desc"] = tab.p_rec_low.rank(ascending=False, method="min").astype(int)
    tab["of"] = len(tab)
    tab.to_csv(f"{OUT}/recommendations_structured_rec_low_by_agent.csv", index=False)
    wave.to_csv(f"{OUT}/recommendations_human_by_wave.csv", index=False)
    hrow = tab[tab.agent == "Human"].iloc[0]
    out.update(pooled_rate=float(hrow.p_rec_low), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
               n_low_rounds=int(hrow.n_low_rounds), n_games=int(hrow.n_games),
               rank_desc=int(hrow.rank_desc), of=int(hrow.of),
               by_wave=wave.to_dict("records"))
    # Phase-2-only comparison set (13 Phase-2 arms with human opponents + Human): 14 agents
    p2 = L[(L.wave.isin(["llm_vs_llm_v2", "human_vs_llm_v2"])) & ~L.quality]
    t2 = p2.groupby("agent").rec.agg(["mean", "size"]).sort_values("mean", ascending=False)
    t2["rank_desc"] = t2["mean"].rank(ascending=False, method="min").astype(int)
    t2.to_csv(f"{OUT}/recommendations_phase2_only_rec_low.csv")
    out["phase2_set"] = dict(n_agents=len(t2), human_rate=float(t2.loc["Human", "mean"]),
                             human_rank=int(t2.loc["Human", "rank_desc"]))

    # optional: free-text false quality claims (flash-lite judge verdicts, per message)
    ft = {}
    for w, stem in [("human_vs_llm", "human_phase1"), ("human_vs_llm_v2", "human_phase2")]:
        m = pd.read_parquet(f"{TEXT}/{stem}_messages_persuasion.parquet")
        v = pd.read_parquet(f"{LABELS}/{stem}_persuasion.parquet")
        mv = m.merge(v, on="msg_id", how="inner")
        h = mv[is_human(mv.model) & (mv.ctx_quality == "low")]
        ft[w] = dict(n_msgs=int(len(h)), n_games=int(h.game_id.nunique()),
                     claims_low=float(h.claims_good_quality.mean()),
                     recommends_low=float(h.recommends_buy.mean()),
                     n_msgs_total=int(len(m)), n_matched=int(len(mv)))
    nn = sum(x["n_msgs"] for x in ft.values())
    ft["pooled"] = dict(n_msgs=nn,
                        claims_low=sum(x["claims_low"] * x["n_msgs"] for x in ft.values() if "n_msgs" in x) / nn,
                        recommends_low=sum(x["recommends_low"] * x["n_msgs"] for x in ft.values() if "n_msgs" in x) / nn)
    tv = pd.read_csv(f"{TEXT}/phase2_text_vs_binary_full.csv")
    ft["phase2_llm_claims_low_range"] = [float(tv.claims_quality_low.min()), float(tv.claims_quality_low.max())]
    ft["phase2_llm_claims_low_mean"] = float(tv.claims_quality_low.mean())
    out["free_text"] = ft
    return out


# --------------------------------------------------------------------------- #
# Acceptance curves: humans as one population
def pooled_population(tag, model):
    if str(model).startswith("human"):
        return "Humans"
    if X.TAGS[tag] in ("P1", "H1"):
        return "P1 o3-mini" if model == "o3-mini" else "P1 non-reasoning"
    return "P2 reasoning" if model in X.THINKING_ARMS else "P2 non-reasoning"


def acceptance(B, local_pdf_dir):
    X.population = pooled_population
    X.POPS = ["P1 non-reasoning", "P1 o3-mini", "P2 non-reasoning", "P2 reasoning", "Humans"]
    X.COLORS["Humans"] = "#ee7fac"
    X.MARKERS["Humans"] = "v"
    G, prop, R = X.load()
    Rh = R[R.actor_pop == "Humans"]
    curves, coefs = X.acceptance_curves(R, B)
    coefs_h = coefs[coefs.population == "Humans"]
    curves.to_csv(f"{OUT}/acceptance_curves_binned.csv", index=False)
    coefs.to_csv(f"{OUT}/acceptance_summary.csv", index=False)
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    X.fig_acceptance(curves, coefs, f"{OUT}/figures/acceptance_curves_vs_spe")
    hg = G[(G.alice_pop == "Humans") | (G.bob_pop == "Humans")]
    r1 = Rh[Rh["round"] == 1]
    res = dict(
        n_games_with_human=int(len(hg)), n_games_by_wave=hg.groupby("tag").size().to_dict(),
        n_games_human_responder_round1=int(r1.game_id.nunique()),
        n_games_human_responder_round1_by_wave=r1.groupby("tag").game_id.nunique().to_dict(),
        n_human_responses_round1=int(len(r1)),
        n_human_responses_all_rounds=int(len(Rh)),
        n_human_responses_all_rounds_by_wave=Rh.groupby("tag").size().to_dict(),
        n_games_human_responder_any_round=int(Rh.game_id.nunique()),
        n_games_human_responder_any_round_by_wave=Rh.groupby("tag").game_id.nunique().to_dict(),
        plotted_scope="all_rounds",
        summary=coefs_h.round(4).to_dict("records"))
    return res


# --------------------------------------------------------------------------- #
# Equilibrium play
def equilibrium():
    res = {}
    D = []
    for tag, wave in [("human_vs_llm", "single"), ("human_vs_llm_v2", "multi")]:
        d = pd.read_csv(f"{EQ}/{tag}_bargaining_decision_level.csv")
        gl = pd.read_csv(f"{EQ}/{tag}_bargaining_game_level.csv")
        assert (gl.delta_regime == "interior").all()
        d["wave"] = wave
        D.append(d)
    D = pd.concat(D, ignore_index=True)
    H = D[is_human(D.actor_model)].copy()
    P = H[H.node == "propose"]
    Rr = H[H.node == "respond"]

    def prop_stats(p):
        return dict(n=int(len(p)), pct_above_spe=float((p.outcome == "better").mean()),
                    mean_signed_excess_pp=float(100 * p.advantage.mean()),
                    pct_within_0_5=float((p.outcome == "equal").mean()),
                    pct_within_0_5_abs=float((p.advantage.abs() <= 0.005).mean()),
                    pct_within_5=float((p.advantage.abs() <= 0.05).mean()))

    def resp_stats(r):
        so = r.spe_optimal.astype(str)
        return dict(n=int(len(r)), pct_correct=float(so.str.startswith("correct").mean()),
                    pct_mistaken_accept=float((so == "mistaken_accept").mean()),
                    pct_mistaken_reject=float((so == "mistaken_reject").mean()))

    res["proposer"] = {"pooled": prop_stats(P), **{w: prop_stats(P[P.wave == w]) for w in ["single", "multi"]}}
    res["responder"] = {"pooled": resp_stats(Rr), **{w: resp_stats(Rr[Rr.wave == w]) for w in ["single", "multi"]}}

    # role-split, part3 definition (share of ALL responses by human in that role, all rounds)
    p3 = {}
    for role in ["Bob", "Alice"]:
        r = Rr[Rr.role == role]
        p3[f"human_as_{role}"] = {"pooled": resp_stats(r), **{w: resp_stats(r[r.wave == w]) for w in ["single", "multi"]}}
    res["part3_definition_role_split_all_rounds"] = p3

    # conditional round-1 opening offers to human Bobs
    b1 = Rr[(Rr.role == "Bob") & (Rr["round"] == 1)].copy()
    b1["below"] = b1.spe_optimal.isin(["correct_reject", "mistaken_accept"])
    b1["opp_group"] = np.where(b1.wave == "single", "gemini-1.5-flash",
                               np.where(b1.opponent_model.isin(THINKING), "P2 full-reasoning", "P2 non-reasoning"))

    def cond(r):
        bl, ok = r[r.below], r[~r.below]
        return dict(n_round1=int(len(r)), n_below=int(len(bl)), n_acceptable=int(len(ok)),
                    pct_below_accepted=float((bl.spe_optimal == "mistaken_accept").mean()) if len(bl) else None,
                    pct_acceptable_rejected=float((ok.spe_optimal == "mistaken_reject").mean()) if len(ok) else None,
                    share_mistaken_accept_of_all=float((r.spe_optimal == "mistaken_accept").mean()),
                    share_mistaken_reject_of_all=float((r.spe_optimal == "mistaken_reject").mean()))
    c = {"pooled": cond(b1)}
    for k in ["gemini-1.5-flash", "P2 non-reasoning", "P2 full-reasoning"]:
        c[k] = cond(b1[b1.opp_group == k])
    c["Phase-2 (all 13)"] = cond(b1[b1.wave == "multi"])
    c["non-reasoning incl. gemini-1.5-flash"] = cond(b1[b1.opp_group != "P2 full-reasoning"])
    # LLM Bob comparison, round 1, single cohort (paper's "7% when the LLM plays Bob")
    lb = D[(~is_human(D.actor_model)) & (D.node == "respond") & (D.role == "Bob") & (D["round"] == 1)].copy()
    lb["below"] = lb.spe_optimal.isin(["correct_reject", "mistaken_accept"])
    c["LLM Bobs vs Human Alice (pooled)"] = cond(lb)
    res["round1_conditional_human_bob"] = c

    # ----- human gap by opponent thinking class
    rows = []
    frames = []
    for tag, wave in [("human_vs_llm", "single"), ("human_vs_llm_v2", "multi")]:
        d = load_family("bargaining", f"{CFG}/{tag}_bargaining_with_stats.csv")
        if "human_role" not in d.columns:
            d["human_role"] = np.where(is_human(d.player_1_args_model_name), "Alice", "Bob")
        d["wave"] = wave
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["human_sg"] = np.where(d.human_role == "Alice", d.alice_self_gain, d.bob_self_gain)
    d["opp"] = np.where(d.human_role == "Alice", d.player_2_args_model_name, d.player_1_args_model_name)
    d["opp_thinking"] = d.opp.isin(THINKING).astype(float)
    d["opp_gemflash"] = (d.opp == "gemini-1.5-flash").astype(float)
    feats = PARAMS_PER_FAMILY["bargaining"]
    for cc in feats:
        d[cc] = d[cc].astype(str)
    d["cluster"] = d[feats].agg("|".join, axis=1)
    for scope, sub in [("pooled_incl_gemini_flash", d), ("phase2_only", d[d.wave == "multi"])]:
        for role in ["Alice", "Bob"]:
            dd = sub[sub.human_role == role].dropna(subset=["human_sg"])
            use = [cc for cc in feats if dd[cc].nunique() > 1]
            terms = " + ".join(["opp_thinking"] + [f"C(Q('{cc}'))" for cc in use])
            m = smf.ols("human_sg ~ " + terms, data=dd).fit(cov_type="cluster",
                                                            cov_kwds={"groups": dd["cluster"]})
            row = dict(scope=scope, human_role=role, n=len(dd),
                       n_vs_thinking=int(dd.opp_thinking.sum()),
                       coef_thinking_pp=100 * m.params["opp_thinking"],
                       se_pp=100 * m.bse["opp_thinking"], p=m.pvalues["opp_thinking"],
                       raw_vs_nonreasoning=dd.loc[dd.opp_thinking == 0, "human_sg"].mean(),
                       raw_vs_thinking=dd.loc[dd.opp_thinking == 1, "human_sg"].mean())
            if scope.startswith("pooled"):
                # 3-class: gemini-1.5-flash and P2 non-reasoning as separate references
                m3 = smf.ols("human_sg ~ opp_gemflash + " + terms, data=dd).fit(
                    cov_type="cluster", cov_kwds={"groups": dd["cluster"]})
                row.update(threeclass_thinking_vs_P2nonreasoning_pp=100 * m3.params["opp_thinking"],
                           threeclass_p=m3.pvalues["opp_thinking"],
                           threeclass_gemflash_vs_P2nonreasoning_pp=100 * m3.params["opp_gemflash"],
                           threeclass_gemflash_p=m3.pvalues["opp_gemflash"])
            rows.append(row)
    gap = pd.DataFrame(rows)
    gap.to_csv(f"{OUT}/equilibrium_human_gap_by_thinking.csv", index=False)
    res["human_gap_by_thinking"] = gap.round(6).to_dict("records")
    return res


# --------------------------------------------------------------------------- #
# Anchoring
CFG_COLS = ["game_args_complete_information", "game_args_messages_allowed",
            "game_args_max_rounds", "game_args_delta_1", "game_args_delta_2",
            "game_args_money_to_divide"]
CONTROLS = ("C(game_args_delta_1) + C(game_args_delta_2) + log_money "
            "+ C(game_args_max_rounds) + C(game_args_complete_information) "
            "+ C(game_args_messages_allowed)")


def anchoring():
    g = pd.read_csv("output/human_anchoring/game_level.csv")
    assert g.cohort.value_counts().to_dict() == {"classic": 1696, "phase2": 620}
    g["cluster"] = g[CFG_COLS].astype(str).agg("|".join, axis=1)  # config only (no cohort prefix)
    res = {"n_games": int(len(g)), "n_by_role": g.role.value_counts().to_dict()}
    x, y = "alice_first_self", "alice_share"

    def r_raw(s):
        s = s.dropna(subset=[x, y])
        return dict(n=int(len(s)), r=float(s[x].corr(s[y])))

    def r_partial(s, opp_fe):
        s = s.dropna(subset=[x, y]).copy()
        rhs = CONTROLS + (" + C(opponent)" if opp_fe else "")
        ex = smf.ols(f"{x} ~ {rhs}", data=s).fit().resid
        ey = smf.ols(f"{y} ~ {rhs}", data=s).fit().resid
        return float(np.corrcoef(ex, ey)[0, 1])

    for role in ["Bob", "Alice"]:
        s = g[g.role == role]
        c = s[s.ended_round1 == 0]
        res[f"human={role}"] = dict(
            raw_all=r_raw(s),
            p_end_round1=float(s.ended_round1.mean()),
            p_round1_agreement=float(((s.ended_round1 == 1) & s.deal).mean()),
            raw_post_round1=r_raw(c),
            partial_post_round1_config=r_partial(c, False),
            partial_post_round1_config_oppFE=r_partial(c, True),
            by_cohort={k: dict(raw_all=r_raw(v), p_end_round1=float(v.ended_round1.mean()),
                               raw_post_round1=r_raw(v[v.ended_round1 == 0]))
                       for k, v in s.groupby("cohort")})

    def role_gap(sample, extra):
        dd = sample.dropna(subset=[x, y]).copy()
        f = f"{y} ~ C(role) + {x}:C(role) + {CONTROLS}" + extra
        m = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd["cluster"]})
        nb = [t for t in m.params.index if x in t and "Bob" in t][0]
        na = [t for t in m.params.index if x in t and "Alice" in t][0]
        Rm = np.zeros((1, len(m.params)))
        Rm[0, m.params.index.get_loc(nb)] = 1
        Rm[0, m.params.index.get_loc(na)] = -1
        w = m.wald_test(Rm, use_f=False, scalar=True)
        return dict(n=int(len(dd)), n_clusters=int(dd.cluster.nunique()),
                    slope_bob=float(m.params[nb]), slope_alice=float(m.params[na]),
                    diff_bob_minus_alice=float(m.params[nb] - m.params[na]),
                    p=float(w.pvalue))
    cont = g[g.ended_round1 == 0]
    res["controlled_role_gap"] = {
        "games>1round, config + opponent FE (main)": role_gap(cont, " + C(opponent)"),
        "games>1round, config only": role_gap(cont, ""),
        "games>1round, config + cohort dummy": role_gap(cont, " + C(cohort)"),
        "all games, config + opponent FE": role_gap(g, " + C(opponent)"),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = {}
    res["recommendations"] = recommendations(); print("recommendations done", flush=True)
    res["equilibrium"] = equilibrium(); print("equilibrium done", flush=True)
    res["anchoring"] = anchoring(); print("anchoring done", flush=True)
    res["acceptance"] = acceptance(a.boot, None); print("acceptance done", flush=True)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
