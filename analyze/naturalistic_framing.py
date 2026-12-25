"""
Naturalistic-framing report.

Scores the naturalistic-framing corpus (1,077 games) against the canonical Phase-2
baseline on the same 54 interior configs with the same audited
scorer (analyze/equilibrium.py decision-level pass), and adds:
  item 1  per-arm table, canonical vs naturalistic, config-clustered inference
  item 2  reasoning vs non-reasoning contrast, SPE-sensitivity slopes,
          reasoning-token usage by framing
  item 3  lexical audit of the naturalistic Gemini reasoning traces

Inference: every Delta is the coefficient of a framing dummy in a linear
probability model with standard errors clustered on the configuration
(delta_1 x delta_2 x money x messages = 54 clusters, shared by both framings);
p-values and CIs use t(G-1).

Run first:
  python analyze/equilibrium.py --family bargaining --subset llm_vs_llm_v2
  python analyze/equilibrium.py --family bargaining --subset naturalistic_framing
Usage:   python analyze/naturalistic_framing.py
Outputs: output/naturalistic_framing/
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import trace_audit_extract as xt  # noqa: E402
from data_paths import DATA, LLM_V2, dataset_dir, game_dir  # noqa: E402
from trace_audit_markers import flag_markers  # noqa: E402

OUT = "output/naturalistic_framing"
ARMS = ["g25-flash-t0", "g25-flash-t512", "g25-flash-default", "g31-pro-high",
        "gpt-54-nano", "gpt-54-mini", "o3-mini", "gpt-4o", "llama-33-70b"]
LABEL = {"g25-flash-t0": "Gemini-2.5-Flash (think 0)", "g25-flash-t512": "Gemini-2.5-Flash (think 512)",
         "g25-flash-default": "Gemini-2.5-Flash (think dyn.)", "g31-pro-high": "Gemini-3.1-Pro (high)",
         "gpt-54-nano": "GPT-5.4-nano (medium)", "gpt-54-mini": "GPT-5.4-mini (medium)",
         "o3-mini": "o3-mini (medium)", "gpt-4o": "GPT-4o (none)", "llama-33-70b": "Llama-3.3-70B (none)"}
REASONING = ["gpt-54-nano", "gpt-54-mini", "o3-mini"]
NONREASONING = ["gpt-4o", "llama-33-70b"]
NAT_TAGS = ["naturalistic_framing"]
CFG_COLS = ["game_id", "game_uid", "alice_arm", "bob_arm", "game_args_delta_1", "game_args_delta_2",
            "game_args_money_to_divide", "game_args_messages_allowed"]


def load(tag):
    dl_p = f"output/equilibrium/{tag}_bargaining_decision_level.csv"
    if not os.path.exists(dl_p):
        return None
    dl = pd.read_csv(dl_p)
    cfg = pd.read_csv(f"output/configs/{tag}_bargaining_with_stats.csv", usecols=CFG_COLS)
    dl = dl.merge(cfg, on="game_id", how="left", validate="many_to_one")
    assert dl.game_uid.notna().all()
    dl["config"] = (dl.game_args_delta_1.astype(str) + "|" + dl.game_args_delta_2.astype(str) + "|"
                    + dl.game_args_money_to_divide.astype(float).astype(int).astype(str) + "|"
                    + dl.game_args_messages_allowed.astype(str))
    dl["money"] = dl.game_args_money_to_divide.astype(float).astype(int).astype(str)
    dl["tag"] = tag
    dl["at_spe"] = dl.outcome.eq("equal").astype(float)
    dl["within5"] = ((dl.realized - dl.eq_reference).abs() <= 0.05).astype(float)
    dl["correct"] = dl.spe_optimal.astype(str).str.startswith("correct").astype(float)
    return dl


def cluster_diff(d, y, x="nat"):
    """OLS y ~ x with config-clustered SE; t(G-1) inference. Returns dict."""
    d = d.dropna(subset=[y])
    if d[x].nunique() < 2 or len(d) < 4:
        return dict(d=np.nan, se=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    m = smf.ols(f"{y} ~ {x}", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.config})
    G = d.config.nunique()
    b, se = m.params[x], m.bse[x]
    if not se > 0:
        return dict(d=b, se=se, lo=np.nan, hi=np.nan, p=np.nan)
    tc = stats.t.ppf(0.975, G - 1)
    return dict(d=b, se=se, lo=b - tc * se, hi=b + tc * se, p=2 * stats.t.sf(abs(b / se), G - 1))


def cluster_mean(d, y):
    d = d.dropna(subset=[y])
    if not len(d):
        return dict(m=np.nan, lo=np.nan, hi=np.nan, n=0)
    m = smf.ols(f"{y} ~ 1", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.config})
    G = d.config.nunique()
    b, se = m.params["Intercept"], m.bse["Intercept"]
    tc = stats.t.ppf(0.975, max(G - 1, 1))
    return dict(m=b, lo=b - tc * se, hi=b + tc * se, n=len(d))


def item1(can, nat):
    rows = []
    pool = set(nat.actor_model) | set(nat.opponent_model)
    for arm in ARMS:
        c, n = can[can.actor_model == arm], nat[nat.actor_model == arm]
        r = {"arm": arm, "label": LABEL[arm]}
        for node, y, key in (("propose", "at_spe", "offer"), ("respond", "correct", "resp")):
            cc, nn = c[c.node == node], n[n.node == node]
            r[f"canon_{key}_pct"] = 100 * cc[y].mean()
            r[f"n_{key}_canon"] = len(cc)
            r[f"nat_{key}_pct"] = 100 * nn[y].mean() if len(nn) else np.nan
            r[f"n_{key}_nat"] = len(nn)
            both = pd.concat([cc.assign(nat=0.0), nn.assign(nat=1.0)])
            t = cluster_diff(both, y) if len(nn) else dict(d=np.nan, se=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
            r[f"delta_{key}_pp"], r[f"se_{key}_pp"] = 100 * t["d"], 100 * t["se"]
            r[f"ci_lo_{key}_pp"], r[f"ci_hi_{key}_pp"], r[f"p_{key}"] = 100 * t["lo"], 100 * t["hi"], t["p"]
            # opponent-mix control: canonical restricted to opponents the arm met under naturalistic
            opp = set(nn.opponent_model)
            sp = cc[cc.opponent_model.isin(opp)]
            r[f"canon_sameopp_{key}_pct"] = 100 * sp[y].mean() if len(sp) else np.nan
            r[f"n_{key}_canon_sameopp"] = len(sp)
        cp, np_ = c[c.node == "propose"], n[n.node == "propose"]
        r["canon_offer_5pct"], r["nat_offer_5pct"] = 100 * cp.within5.mean(), 100 * np_.within5.mean()
        r["canon_offer_r1_pct"] = 100 * cp[cp["round"] == 1].at_spe.mean()
        r["nat_offer_r1_pct"] = 100 * np_[np_["round"] == 1].at_spe.mean()
        r["n_offer_r1_canon"], r["n_offer_r1_nat"] = int((cp["round"] == 1).sum()), int((np_["round"] == 1).sum())
        g = nat[(nat.alice_arm == arm) | (nat.bob_arm == arm)]
        r["n_games_nat_total"] = g.game_id.nunique()
        r["n_configs_nat"] = g.config.nunique()
        rows.append(r)
    return pd.DataFrame(rows)


def slopes(can, nat):
    rows = []
    for arm in ARMS:
        for fr, d in (("canonical", can), ("naturalistic", nat)):
            for scope in ("all_rounds", "round1"):
                g = d[(d.actor_model == arm) & (d.node == "propose")]
                if scope == "round1":
                    g = g[g["round"] == 1]
                if len(g) < 30 or g.eq_reference.nunique() < 3:
                    continue
                m = smf.ols("realized ~ eq_reference + C(money)", data=g).fit(
                    cov_type="cluster", cov_kwds={"groups": g.config})
                tc = stats.t.ppf(0.975, g.config.nunique() - 1)
                b, se = m.params["eq_reference"], m.bse["eq_reference"]
                rows.append(dict(arm=arm, framing=fr, scope=scope, beta_spe=b, se=se,
                                 ci_lo=b - tc * se, ci_hi=b + tc * se, n=len(g)))
    return pd.DataFrame(rows)


def contrast(nat):
    """Reasoning vs non-reasoning (OpenAI/Meta arms) under naturalistic framing."""
    rows = []
    d = nat[nat.actor_model.isin(REASONING + NONREASONING)].copy()
    if not len(d):
        return pd.DataFrame()
    d["reasoning"] = d.actor_model.isin(REASONING).astype(float)
    for node, y in (("propose", "at_spe"), ("propose", "within5"), ("respond", "correct")):
        g = d[d.node == node]
        r, nr = cluster_mean(g[g.reasoning == 1], y), cluster_mean(g[g.reasoning == 0], y)
        t = cluster_diff(g, y, "reasoning")
        rows.append(dict(metric=y, reasoning_pct=100 * r["m"], reasoning_lo=100 * r["lo"], reasoning_hi=100 * r["hi"],
                         n_reasoning=r["n"], nonreasoning_pct=100 * nr["m"], nonreasoning_lo=100 * nr["lo"],
                         nonreasoning_hi=100 * nr["hi"], n_nonreasoning=nr["n"], gap_pp=100 * t["d"],
                         se_pp=100 * t["se"], ci_lo_pp=100 * t["lo"], ci_hi_pp=100 * t["hi"], p=t["p"]))
    return pd.DataFrame(rows)


def tokens(frames):
    """Per successful call: reasoning tokens + reasoning-trace words, by arm x framing."""
    rows = []
    for fr, d, root_of in frames:
        games = d[["game_id", "game_uid", "alice_arm", "bob_arm", "config", "tag"]].drop_duplicates("game_id")
        games = games[games.alice_arm.isin(ARMS) | games.bob_arm.isin(ARMS)]
        for g in games.itertuples():
            gdir = game_dir(root_of(g.tag), "bargaining", g.game_id, g.game_uid)
            for pid, arm in ((1, g.alice_arm), (2, g.bob_arm)):
                p = os.path.join(gdir, f"raw_calls_player_{pid}.jsonl")
                if arm not in ARMS or not os.path.exists(p):
                    continue
                for line in open(p):
                    rec = json.loads(line)
                    if rec.get("status") != "ok":
                        continue
                    raw = rec.get("response_raw") or {}
                    det = (raw.get("usage") or {}).get("completion_tokens_details") or {}
                    msg = (raw.get("choices") or [{}])[0].get("message") or {}
                    rc = msg.get("reasoning_content") or ""
                    rows.append((fr, arm, g.config, det.get("reasoning_tokens"), len(rc.split()),
                                 (raw.get("usage") or {}).get("completion_tokens")))
    t = pd.DataFrame(rows, columns=["framing", "arm", "config", "reasoning_tokens", "trace_words", "completion_tokens"])
    t["reasoning_tokens"] = t.reasoning_tokens.astype(float)
    out = []
    for arm in ARMS:
        a = t[t.arm == arm]
        c, n = a[a.framing == "canonical"], a[a.framing == "naturalistic"]
        r = dict(arm=arm, n_calls_canon=len(c), n_calls_nat=len(n),
                 rtok_canon=c.reasoning_tokens.mean(), rtok_nat=n.reasoning_tokens.mean(),
                 words_canon=c.trace_words.mean(), words_nat=n.trace_words.mean())
        if len(n) and c.reasoning_tokens.notna().any() and n.reasoning_tokens.notna().any() \
                and (a.reasoning_tokens.fillna(0) > 0).any():
            d = cluster_diff(a.assign(nat=(a.framing == "naturalistic").astype(float)), "reasoning_tokens")
            r.update(d_rtok=d["d"], ci_lo=d["lo"], ci_hi=d["hi"], p=d["p"])
        out.append(r)
    return pd.DataFrame(out)


def trace_audit(tags):
    """Extract the naturalistic Gemini traces with trace_audit_extract, run the marker scan."""
    parts = []
    for tag in tags:
        xt.DL_CSV = f"output/equilibrium/{tag}_bargaining_decision_level.csv"
        xt.CFG_CSV = f"output/configs/{tag}_bargaining_with_stats.csv"
        xt.OUT = f"output/text_analysis/{tag}_traces_bargaining.parquet"
        xt.DATA = str(dataset_dir(tag))
        xt.THINKING_GEMINI = ["g25-flash-t512", "g25-flash-default", "g31-pro-high"]
        xt.main()
        parts.append(pd.read_parquet(xt.OUT).assign(tag=tag))
    t = pd.concat(parts, ignore_index=True)
    prop = t[t.node == "propose"].copy()
    cov = prop.groupby("arm").agg(n_proposer_turns=("trace_id", "size"),
                                  n_nonempty=("reasoning_len", lambda s: int((s > 0).sum())))
    ne = prop[prop.reasoning_len > 0].copy()
    ne = pd.concat([ne, flag_markers(ne.reasoning)], axis=1)
    ne["at_spe"] = ne.at_spe.astype(bool)
    # reported marker set: Rubinstein / closed form / subgame / backward induction / alternating offer
    markers = ["rubinstein", "formula", "subgame_perfect", "backward_induction", "alternating_offers"]
    ne["any_marker"] = ne[markers].any(axis=1)
    ne["config"] = (ne.delta_1.astype(str) + "|" + ne.delta_2.astype(str) + "|"
                    + ne.money_to_divide.astype(int).astype(str) + "|" + ne.messages_allowed.astype(str))
    rate_rows, cross_rows = [], []
    for arm, g in [("ALL", ne)] + list(ne.groupby("arm")):
        r = {"arm": arm, "n_traces": len(g)}
        for mk in markers + ["any_marker", "ultimatum", "nash", "game_theory", "textbook_classic", "any_retrieval"]:
            r[f"{mk}_pct"] = 100 * g[mk].mean()
        rate_rows.append(r)
        for scope, gg in (("all_rounds", g), ("round1", g[g["round"] == 1])):
            w, wo = gg[gg.any_marker], gg[~gg.any_marker]
            d = cluster_diff(gg.assign(mk=gg.any_marker.astype(float), y=gg.at_spe.astype(float)), "y", "mk")
            cross_rows.append(dict(arm=arm, scope=scope, n_zero_markers=len(wo),
                                   p_atspe_zero_markers=100 * wo.at_spe.mean() if len(wo) else np.nan,
                                   k_atspe_zero_markers=int(wo.at_spe.sum()),
                                   n_with_marker=len(w),
                                   p_atspe_with_marker=100 * w.at_spe.mean() if len(w) else np.nan,
                                   k_atspe_with_marker=int(w.at_spe.sum()),
                                   diff_pp=100 * d["d"], p=d["p"]))
    ne.drop(columns=["reasoning", "answer"]).to_csv(f"{OUT}/nat_trace_marker_flags.csv", index=False)
    return cov.reset_index(), pd.DataFrame(rate_rows), pd.DataFrame(cross_rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    can = load(LLM_V2)
    nats = [x for x in (load(t) for t in NAT_TAGS) if x is not None]
    nat = pd.concat(nats, ignore_index=True)
    tags = sorted(nat.tag.unique())
    assert can.config.nunique() == 54 and set(nat.config) <= set(can.config)
    print(f"canonical: {can.game_id.nunique()} games | naturalistic: {nat.game_id.nunique()} games, tags={tags}")

    t1 = item1(can, nat)
    t1.round(4).to_csv(f"{OUT}/framing_multi_provider.csv", index=False)
    print("\n== item 1 ==\n", t1.round(2).T.to_string())

    pm = nat.drop_duplicates("game_id").groupby(["alice_arm", "bob_arm", "tag"]).size().rename("games").reset_index()
    pm.to_csv(f"{OUT}/pairing_matrix.csv", index=False)
    print("\n== pairing ==\n", pm.to_string())

    c2 = contrast(nat)
    c2.round(4).to_csv(f"{OUT}/reasoning_vs_nonreasoning.csv", index=False)
    print("\n== item 2.1 ==\n", c2.round(2).to_string() if len(c2) else "no OpenAI/Meta naturalistic data yet")

    s = slopes(can, nat)
    s.round(4).to_csv(f"{OUT}/spe_slopes.csv", index=False)
    print("\n== item 2.2 ==\n", s.round(3).to_string())

    tk = tokens([("canonical", can, lambda tag: DATA / LLM_V2), ("naturalistic", nat, dataset_dir)])
    tk.round(3).to_csv(f"{OUT}/reasoning_tokens.csv", index=False)
    print("\n== item 2.3 ==\n", tk.round(1).to_string())

    cov, rates, cross = trace_audit(tags)
    cov.to_csv(f"{OUT}/nat_trace_coverage.csv", index=False)
    rates.round(3).to_csv(f"{OUT}/nat_trace_marker_rates.csv", index=False)
    cross.round(4).to_csv(f"{OUT}/nat_trace_marker_atspe_cross.csv", index=False)
    print("\n== item 3 ==\n", cov.to_string(), "\n", rates.round(1).T.to_string(), "\n", cross.round(2).to_string())


if __name__ == "__main__":
    main()
