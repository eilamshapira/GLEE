"""Why SPE adherence does not buy realized self-gain.

Mechanistic decomposition of the gap between equilibrium adherence and realized
payoff on the Rubinstein-solvable bargaining cell (complete information,
max_rounds = 99, interior discounting delta_1, delta_2 < 1), stratified by
opponent population. Fairness is out of scope (no fairness metrics here).

Inputs (read-only; produced by analyze/equilibrium.py):
    output/equilibrium/{tag}_bargaining_{game,decision}_level.csv
    output/configs/{tag}_bargaining_with_stats.csv   (money / messages -> config id)
for tag in llm_vs_llm (Phase 1), llm_vs_llm_v2 (Phase 2), human_vs_llm
(single-opponent human cohort), human_vs_llm_v2 (multi-opponent human cohort).

Analyses
    1. Opening offers (round-1 Alice proposal) relative to p*, per focal agent.
    2. Acceptance curves: P(accept) vs offered share minus the responder's SPE
       reservation (= continuation value; identical to the SPE responder share
       by stationarity) and vs the raw offered share, per responder population;
       logit accept ~ offered + reservation -> reservation-sensitivity ratio.
    3. Delay / disagreement / discount erosion per focal proposer x opponent.
    4. Payoff decomposition: realized Alice share (discounted) for SPE-consistent
       vs other openings, by opponent population; empirically optimal opening
       claim against each population's round-1 acceptance curve vs p*.
    5. Gemini-2.5-Flash thinking-budget ladder (only the budget changes): the
       causal contrast, with config + opponent fixed effects.
Uncertainty: cluster bootstrap over configurations (delta_1, delta_2, money,
messages); regressions use config-clustered SEs.

Usage: python analyze/adherence_payoff_gap.py [--boot 500] [--figures-only]
Outputs: output/adherence_payoff_gap/
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EQ = "output/equilibrium"
CFG = "output/configs"
OUT = "output/adherence_payoff_gap"
TAGS = {"llm_vs_llm": "P1", "llm_vs_llm_v2": "P2",
        "human_vs_llm": "H1", "human_vs_llm_v2": "H2"}

THINKING_ARMS = {"g25-flash-t512", "g25-flash-default", "g35-flash-low",
                 "g35-flash-high", "g31-pro-low", "g31-pro-high",
                 "gpt-54-mini", "gpt-54-nano", "o3-mini"}
LADDER = ["g25-flash-t0", "g25-flash-t512", "g25-flash-default"]
POPS = ["P1 non-reasoning", "P1 o3-mini", "P2 non-reasoning", "P2 reasoning",
        "Humans (single-opp.)", "Humans (multi-opp.)"]
COLORS = dict(zip(POPS, ["#257de0", "#f47230", "#00b894", "#f2a600",
                         "#ee7fac", "#008a17"]))
MARKERS = dict(zip(POPS, ["o", "s", "^", "D", "v", "P"]))
AT_SPE = 0.005    # strict tolerance (paper)
NEAR_SPE = 0.05   # lenient tolerance (paper)
RNG = np.random.default_rng(28)


def population(tag: str, model: str) -> str:
    if model == "human":
        return "Humans (single-opp.)"
    if model == "human-phase2":
        return "Humans (multi-opp.)"
    if TAGS[tag] in ("P1", "H1"):
        return "P1 o3-mini" if model == "o3-mini" else "P1 non-reasoning"
    return "P2 reasoning" if model in THINKING_ARMS else "P2 non-reasoning"


def agent_label(tag: str, model: str) -> str:
    if model in ("human", "human-phase2"):
        return population(tag, model)
    return f"{'P1' if TAGS[tag] in ('P1', 'H1') else 'P2'}:{model}"


# --------------------------------------------------------------------------- #
def load():
    games, decs = [], []
    for tag in TAGS:
        gl = pd.read_csv(f"{EQ}/{tag}_bargaining_game_level.csv")
        dl = pd.read_csv(f"{EQ}/{tag}_bargaining_decision_level.csv")
        cf = pd.read_csv(f"{CFG}/{tag}_bargaining_with_stats.csv",
                         usecols=["game_id", "game_args_money_to_divide",
                                  "game_args_messages_allowed"]).drop_duplicates("game_id")
        gl = gl[gl.delta_regime == "interior"].merge(cf, on="game_id", how="left")
        gl["config"] = (gl.delta_1.astype(str) + "|" + gl.delta_2.astype(str) + "|"
                        + gl.game_args_money_to_divide.astype(str) + "|"
                        + gl.game_args_messages_allowed.astype(str))
        gl["dpair"] = gl.delta_1.astype(str) + "|" + gl.delta_2.astype(str)
        gl["tag"] = tag
        gl["alice_pop"] = [population(tag, m) for m in gl.alice_model]
        gl["bob_pop"] = [population(tag, m) for m in gl.bob_model]
        gl["alice_agent"] = [agent_label(tag, m) for m in gl.alice_model]
        gl["bob_agent"] = [agent_label(tag, m) for m in gl.bob_model]
        # nominal (undiscounted) Alice share, for discount-erosion accounting
        gl["alice_nominal_share"] = np.where(
            gl.reached_deal, gl.alice_realized_share / gl.delta_1 ** (gl.rounds_played - 1), 0.0)
        dl = dl[dl.game_id.isin(gl.game_id)].copy()
        dl["tag"] = tag
        dl = dl.merge(gl[["game_id", "config", "dpair", "p_star", "delta_1", "delta_2"]],
                      on="game_id", how="left")
        dl["actor_pop"] = [population(tag, m) for m in dl.actor_model]
        dl["opp_pop"] = [population(tag, m) for m in dl.opponent_model]
        dl["actor_agent"] = [agent_label(tag, m) for m in dl.actor_model]
        games.append(gl)
        decs.append(dl)
    G = pd.concat(games, ignore_index=True)
    D = pd.concat(decs, ignore_index=True)
    # pair proposals with their responses (one offer per round)
    prop = D[D.node == "propose"].copy()
    resp = D[D.node == "respond"][["tag", "game_id", "round", "decision"]]
    prop = prop.merge(resp, on=["tag", "game_id", "round"], how="left", suffixes=("_x", ""))
    prop = prop.drop(columns=[c for c in prop.columns if c.endswith("_x")])
    prop["accepted"] = prop.decision.eq("accept")
    R = D[D.node == "respond"].copy()
    R["accepted"] = R.decision.eq("accept").astype(int)
    R["x_res"] = R.realized - R.eq_reference          # offered minus reservation
    return G, prop, R


# --------------------------------------------------------------------------- #
def cluster_boot(df, fn, B, cluster="config"):
    """Percentile CI of fn(df) under resampling of whole clusters."""
    groups = {k: v for k, v in df.groupby(cluster)}
    keys = np.array(list(groups))
    if len(keys) < 2:
        return np.nan, np.nan
    vals = []
    for _ in range(B):
        samp = RNG.choice(keys, size=len(keys), replace=True)
        try:
            vals.append(fn(pd.concat([groups[k] for k in samp], ignore_index=True)))
        except Exception:
            continue
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    if len(vals) < 10:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cluster_boot_vec(df, fn, B, cluster="config"):
    """Like cluster_boot for a vector-valued statistic; returns list of (lo, hi)."""
    groups = {k: v for k, v in df.groupby(cluster)}
    keys = np.array(list(groups))
    vals = []
    for _ in range(B):
        samp = RNG.choice(keys, size=len(keys), replace=True)
        try:
            vals.append(fn(pd.concat([groups[k] for k in samp], ignore_index=True)))
        except Exception:
            continue
    v = np.vstack(vals)
    return [(float(np.nanpercentile(v[:, j], 2.5)), float(np.nanpercentile(v[:, j], 97.5)))
            for j in range(v.shape[1])]


def mean_ci(df, col, B, cluster="config"):
    """Fast cluster bootstrap of a mean via multinomial cluster weights."""
    d = df[[cluster, col]].dropna()
    if d.empty:
        return np.nan, np.nan, np.nan
    agg = d.groupby(cluster)[col].agg(["sum", "count"])
    k = len(agg)
    if k < 2:
        return d[col].mean(), np.nan, np.nan
    W = RNG.multinomial(k, np.full(k, 1.0 / k), size=max(B, 1000))
    num, den = W @ agg["sum"].to_numpy(float), W @ agg["count"].to_numpy(float)
    est = num[den > 0] / den[den > 0]
    return d[col].mean(), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


# --------------------------------------------------------------------------- #
# 1. Opening offers
def opening_offers(prop, G, B):
    op = prop[(prop["round"] == 1) & (prop.role == "Alice")].copy()
    op["d"] = op.advantage
    rows = []
    for agent, g in op.groupby("actor_agent"):
        m, lo, hi = mean_ci(g, "d", B)
        rows.append(dict(agent=agent, population=g.actor_pop.iloc[0], n=len(g),
                         claim_mean=g.realized.mean(), d_mean=m, d_lo=lo, d_hi=hi,
                         d_p10=g.d.quantile(.1), d_median=g.d.median(), d_p90=g.d.quantile(.9),
                         at_spe=(g.d.abs() <= AT_SPE).mean(),
                         near_spe=(g.d.abs() <= NEAR_SPE).mean(),
                         over_reach=(g.d > NEAR_SPE).mean(),
                         under_reach=(g.d < -NEAR_SPE).mean(),
                         accepted_r1=g.accepted.mean()))
    return pd.DataFrame(rows).sort_values(["population", "agent"]), op


# --------------------------------------------------------------------------- #
# 2. Acceptance curves
BINS = [-1.0, -0.20, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.20, 1.0]
SBINS = [0, .2, .3, .35, .4, .45, .5, .55, .6, 1.0001]


def acceptance_curves(R, B):
    rows, coefs = [], []
    for scope, sub in [("round1_bob", R[(R["round"] == 1)]), ("all_rounds", R)]:
        for pop in POPS:
            g = sub[sub.actor_pop == pop]
            if len(g) < 20:
                continue
            for var, bins in [("x_res", BINS), ("realized", SBINS)]:
                g = g.assign(bin=pd.cut(g[var], bins, include_lowest=True))
                for b, gb in g.groupby("bin", observed=True):
                    if len(gb) < 5:
                        continue
                    _, lo, hi = mean_ci(gb, "accepted", B)
                    rows.append(dict(scope=scope, population=pop, xvar=var, bin=str(b),
                                     x_mid=gb[var].mean(), n=len(gb),
                                     p_accept=gb.accepted.mean(), lo=lo, hi=hi))
            # point estimates at key offers
            at = g[g.x_res.abs() <= 0.02]
            above = g[g.x_res > 0.02]
            # logit accept ~ offered + reservation (cluster-robust)
            try:
                fit = smf.glm("accepted ~ realized + eq_reference", data=g,
                              family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": pd.factorize(g.config)[0]})
                b_off, b_res = fit.params["realized"], fit.params["eq_reference"]
                se_off, se_res = fit.bse["realized"], fit.bse["eq_reference"]
                ratio = -b_res / b_off if b_off != 0 else np.nan
                r_lo, r_hi = cluster_boot(g, lambda d: _ratio(d), max(B // 2, 100))
            except Exception:
                b_off = b_res = se_off = se_res = ratio = r_lo = r_hi = np.nan
            coefs.append(dict(scope=scope, population=pop, n=len(g),
                              p_accept_all=g.accepted.mean(),
                              p_accept_at_spe=at.accepted.mean() if len(at) else np.nan,
                              n_at_spe=len(at),
                              p_accept_above_spe=above.accepted.mean() if len(above) else np.nan,
                              p_accept_below_spe=g[g.x_res < -0.02].accepted.mean(),
                              b_offered=b_off, se_offered=se_off,
                              b_reservation=b_res, se_reservation=se_res,
                              reservation_sensitivity=ratio, rs_lo=r_lo, rs_hi=r_hi))
    return pd.DataFrame(rows), pd.DataFrame(coefs)


def _ratio(d):
    f = smf.glm("accepted ~ realized + eq_reference", data=d,
                family=sm.families.Binomial()).fit()
    return -f.params["eq_reference"] / f.params["realized"]


# --------------------------------------------------------------------------- #
# 3 + 4. Delay, disagreement, payoff by focal proposer and opponent
def delay_payoff(G, op, B):
    first = op[["tag", "game_id", "d", "accepted"]].rename(
        columns={"d": "open_d", "accepted": "r1_accept"})
    GG = G.merge(first, on=["tag", "game_id"], how="left")
    GG["open_class"] = np.where(GG.open_d.abs() <= NEAR_SPE, "SPE-consistent (+-5%)", "other")
    GG["erosion"] = GG.alice_nominal_share - GG.alice_realized_share
    rows = []
    for (ap, bp), g in GG.groupby(["alice_pop", "bob_pop"]):
        if len(g) < 10:
            continue
        rec = dict(alice_pop=ap, bob_pop=bp, n=len(g),
                   r1_accept=g.r1_accept.mean(), rounds_mean=g.rounds_played.mean(),
                   rounds_median=g.rounds_played.median(),
                   disagreement=1 - g.reached_deal.mean(),
                   alice_nominal=g.alice_nominal_share.mean(),
                   discount_erosion=g.erosion.mean(),
                   efficiency_loss=g.efficiency_loss.mean(),
                   p_star=g.p_star.mean())
        for col in ["alice_realized_share", "alice_adv"]:
            m, lo, hi = mean_ci(g, col, B)
            rec.update({col: m, col + "_lo": lo, col + "_hi": hi})
        rows.append(rec)
    by_pop = pd.DataFrame(rows)

    # SPE-consistent vs other openings, by opponent (responder) population
    rows = []
    for bp, g in GG.groupby("bob_pop"):
        for cls, gc in g.groupby("open_class"):
            if len(gc) < 10:
                continue
            m, lo, hi = mean_ci(gc, "alice_adv", B)
            rows.append(dict(bob_pop=bp, open_class=cls, n=len(gc), alice_adv=m,
                             lo=lo, hi=hi, alice_realized=gc.alice_realized_share.mean(),
                             r1_accept=gc.r1_accept.mean(),
                             disagreement=1 - gc.reached_deal.mean(),
                             rounds_mean=gc.rounds_played.mean()))
        # within-config contrast: alice_realized ~ consistent + C(config)
        try:
            f = smf.ols("alice_realized_share ~ I(open_class!='other') + C(config)", data=g).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(g.config)[0]})
            k = [c for c in f.params.index if c.startswith("I(")][0]
            rows.append(dict(bob_pop=bp, open_class="FE contrast (consistent - other)",
                             n=len(g), alice_adv=f.params[k],
                             lo=f.conf_int().loc[k, 0], hi=f.conf_int().loc[k, 1]))
        except Exception:
            pass
    by_class = pd.DataFrame(rows)

    # split by whether the SPE demand is above or below an even split
    GG["spe_side"] = np.select([GG.p_star > 0.52, GG.p_star < 0.48],
                               ["p*>0.5 (demanding)", "p*<0.5 (generous)"], "p*~0.5")
    rows = []
    for (bp, side, cls), g in GG.groupby(["bob_pop", "spe_side", "open_class"]):
        if len(g) < 10:
            continue
        rows.append(dict(bob_pop=bp, spe_side=side, open_class=cls, n=len(g),
                         alice_adv=g.alice_adv.mean(), r1_accept=g.r1_accept.mean(),
                         disagreement=1 - g.reached_deal.mean(),
                         rounds_mean=g.rounds_played.mean()))
    by_side = pd.DataFrame(rows)
    rows = []
    for (ap, bp, side), g in GG.groupby(["alice_pop", "bob_pop", "spe_side"]):
        if len(g) < 10:
            continue
        rows.append(dict(alice_pop=ap, bob_pop=bp, spe_side=side, n=len(g),
                         p_star=g.p_star.mean(), open_claim=(g.open_d + g.p_star).mean(),
                         r1_accept=g.r1_accept.mean(), rounds_mean=g.rounds_played.mean(),
                         alice_nominal=g.alice_nominal_share.mean(),
                         alice_realized=g.alice_realized_share.mean(), alice_adv=g.alice_adv.mean()))
    by_side = pd.concat([by_side.assign(table="bob_pop x spe_side x opening class"),
                         pd.DataFrame(rows).assign(table="alice_pop x bob_pop x spe_side")],
                        ignore_index=True)

    # per-agent realized Alice/Bob share in this cell + rank (o3-mini check)
    rows = []
    for tagset, phase in [(("llm_vs_llm",), "P1"), (("llm_vs_llm_v2",), "P2")]:
        g = GG[GG.tag.isin(tagset)]
        a = g.groupby("alice_agent").agg(alice_share=("alice_realized_share", "mean"),
                                          alice_adv=("alice_adv", "mean"), n_alice=("game_id", "size"))
        b = g.groupby("bob_agent").agg(bob_share=("bob_realized_share", "mean"),
                                        bob_adv=("bob_adv", "mean"), n_bob=("game_id", "size"))
        t = a.join(b)
        t["alice_rank"] = t.alice_share.rank(ascending=False).astype(int)
        t["bob_rank"] = t.bob_share.rank(ascending=False).astype(int)
        t["n_agents"] = len(t)
        t["phase"] = phase
        t.index.name = "agent"
        rows.append(t.reset_index())
    ranks = pd.concat(rows, ignore_index=True)
    return GG, by_pop, by_class, by_side, ranks


# --------------------------------------------------------------------------- #
# 4b. Empirically optimal opening claim vs p*, per responder population
CGRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def _fit_accept(d, hinge):
    form = "accepted ~ realized + eq_reference" + (" + I(np.maximum(realized-0.5,0))" if hinge else "")
    return smf.glm(form, data=d, family=sm.families.Binomial()).fit()


def optimal_offer_stats(r1, GG, pop, hinge=False):
    """Average over the 9 delta-pairs of: SPE payoff, optimal payoff, c*-p*."""
    resp = r1[r1.actor_pop == pop]
    gg = GG[GG.bob_pop == pop]
    fit = _fit_accept(resp, hinge)
    # evaluate only claims whose implied offer lies inside the observed offer support
    s_lo, s_hi = resp.realized.quantile(0.02), resp.realized.quantile(0.98)
    cgrid = CGRID[(1 - CGRID >= s_lo - 1e-9) & (1 - CGRID <= s_hi + 1e-9)]
    rej = gg[gg.r1_accept == False]                 # noqa: E712
    v_pop = rej.alice_realized_share.mean() if len(rej) else 0.0
    v_dp = rej.groupby("dpair").alice_realized_share.agg(["mean", "size"])
    out = []
    for dp, gd in GG.groupby("dpair"):
        p = gd.p_star.iloc[0]
        r = 1 - p
        # shrink delta-pair continuation value toward the population mean
        if dp in v_dp.index:
            m, n = v_dp.loc[dp, "mean"], v_dp.loc[dp, "size"]
            v = (n * m + 10 * v_pop) / (n + 10)
        else:
            v = v_pop
        grid = pd.DataFrame({"realized": 1 - cgrid, "eq_reference": r})
        a = fit.predict(grid).to_numpy()
        e = a * cgrid + (1 - a) * v
        i = int(np.argmax(e))
        a_spe = float(fit.predict(pd.DataFrame({"realized": [r], "eq_reference": [r]}))[0])
        e_spe = a_spe * p + (1 - a_spe) * v
        out.append(dict(dpair=dp, p_star=p, v=v, c_opt=cgrid[i], e_opt=e[i],
                        support_offer_lo=s_lo, support_offer_hi=s_hi,
                        a_opt=a[i], a_spe=a_spe, e_spe=e_spe))
    return pd.DataFrame(out)


def optimal_offers(R, GG, B):
    r1 = R[(R["round"] == 1) & (R.role == "Bob")].copy()
    summ, detail = [], []
    for pop in POPS:
        if (r1.actor_pop == pop).sum() < 30:
            continue
        for hinge in (False, True):
            t = optimal_offer_stats(r1, GG, pop, hinge)
            t["population"], t["spec"] = pop, ("hinge" if hinge else "linear")
            detail.append(t)
            sub_r = r1[r1.actor_pop == pop]

            def stat(dr):
                gg = GG[GG.config.isin(dr.config.unique())]
                s = optimal_offer_stats(dr, gg, pop, hinge)
                return np.array([(s.e_opt - s.e_spe).mean(), (s.c_opt - s.p_star).mean(),
                                 s.a_spe.mean()])
            ci = dict(zip(("gain", "shift", "a_spe"),
                          cluster_boot_vec(sub_r, stat, B if not hinge else max(B // 2, 100))))
            summ.append(dict(population=pop, spec="hinge" if hinge else "linear",
                             n_r1_responses=len(sub_r),
                             accept_prob_at_spe=t.a_spe.mean(),
                             accept_prob_at_spe_lo=ci["a_spe"][0], accept_prob_at_spe_hi=ci["a_spe"][1],
                             e_payoff_spe_offer=t.e_spe.mean(),
                             e_payoff_opt_offer=t.e_opt.mean(),
                             gain_opt_minus_spe=(t.e_opt - t.e_spe).mean(),
                             gain_lo=ci["gain"][0], gain_hi=ci["gain"][1],
                             mean_c_opt_minus_pstar=(t.c_opt - t.p_star).mean(),
                             shift_lo=ci["shift"][0], shift_hi=ci["shift"][1],
                             mean_abs_c_opt_minus_pstar=(t.c_opt - t.p_star).abs().mean(),
                             spe_within_1pp_of_opt=float(((t.e_opt - t.e_spe) < 0.01).mean()),
                             slope_copt_on_pstar=float(np.polyfit(t.p_star, t.c_opt, 1)[0]),
                             offer_support=f"[{t.support_offer_lo.iloc[0]:.2f},{t.support_offer_hi.iloc[0]:.2f}]"))
    return pd.DataFrame(summ), pd.concat(detail, ignore_index=True)


# --------------------------------------------------------------------------- #
# 5. Thinking-budget ladder (causal contrast)
def ladder(GG, op, R, B):
    g2 = GG[GG.tag == "llm_vs_llm_v2"].copy()
    rows = []
    for role, col, opp in [("Alice", "alice_model", "bob_model"), ("Bob", "bob_model", "alice_model")]:
        sub = g2[g2[col].isin(LADDER)].copy()
        sub["rung"] = pd.Categorical(sub[col], LADDER)
        share = "alice_realized_share" if role == "Alice" else "bob_realized_share"
        adv = "alice_adv" if role == "Alice" else "bob_adv"
        for opp_grp, s2 in [("all", sub)] + list(sub.groupby("bob_pop" if role == "Alice" else "alice_pop")):
            for rung, gr in s2.groupby("rung", observed=True):
                m, lo, hi = mean_ci(gr, adv, B)
                rows.append(dict(role=role, opponent=opp_grp, rung=rung, n=len(gr),
                                 share=gr[share].mean(), adv=m, adv_lo=lo, adv_hi=hi,
                                 r1_accept=gr.r1_accept.mean(),
                                 disagreement=1 - gr.reached_deal.mean(),
                                 rounds_mean=gr.rounds_played.mean(),
                                 open_at_spe=(gr.open_d.abs() <= AT_SPE).mean() if role == "Alice" else np.nan,
                                 open_near_spe=(gr.open_d.abs() <= NEAR_SPE).mean() if role == "Alice" else np.nan))
    desc = pd.DataFrame(rows)
    regs = []
    for role, col, opp, share in [("Alice", "alice_model", "bob_model", "alice_realized_share"),
                                  ("Bob", "bob_model", "alice_model", "bob_realized_share")]:
        sub = g2[g2[col].isin(LADDER)].copy()
        sub["rung"] = pd.Categorical(sub[col], LADDER)
        for dv in [share, "r1_accept", "rounds_played"]:
            d = sub.dropna(subset=[dv]).copy()
            d[dv] = d[dv].astype(float)
            f = smf.ols(f"{dv} ~ C(rung) + C(config) + C({opp})", data=d).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(d.config)[0]})
            for k in f.params.index:
                if k.startswith("C(rung)"):
                    ci = f.conf_int().loc[k]
                    regs.append(dict(role=role, dv=dv, term=k.split("T.")[1].rstrip("]"),
                                     vs="g25-flash-t0", coef=f.params[k], lo=ci[0], hi=ci[1],
                                     p=f.pvalues[k], n=int(f.nobs)))
    # does the budget effect on proposer payoff depend on the opponent population?
    sub = g2[g2.alice_model.isin(LADDER)].copy()
    sub["rung"] = pd.Categorical(sub.alice_model, LADDER)
    sub["opp_reasoning"] = (sub.bob_pop == "P2 reasoning").astype(int)
    f = smf.ols("alice_realized_share ~ C(rung)*opp_reasoning + C(config) + C(bob_model)", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.config)[0]})
    for k in f.params.index:
        if "rung" in k:
            ci = f.conf_int().loc[k]
            regs.append(dict(role="Alice", dv="alice_realized_share (x opp_reasoning)", term=k,
                             vs="g25-flash-t0 vs non-reasoning opp", coef=f.params[k],
                             lo=ci[0], hi=ci[1], p=f.pvalues[k], n=int(f.nobs)))
    # ladder as responders: acceptance at/below/above SPE
    rr = R[(R.tag == "llm_vs_llm_v2") & R.actor_model.isin(LADDER)]
    acc = []
    for rung in LADDER:
        g = rr[rr.actor_model == rung]
        acc.append(dict(rung=rung, n=len(g),
                        p_accept_below=g[g.x_res < -0.02].accepted.mean(),
                        p_accept_at=g[g.x_res.abs() <= 0.02].accepted.mean(),
                        p_accept_above=g[g.x_res > 0.02].accepted.mean(),
                        reservation_sensitivity=_safe_ratio(g)))
    return desc, pd.DataFrame(regs), pd.DataFrame(acc)


def _safe_ratio(d):
    try:
        return _ratio(d)
    except Exception:
        return np.nan


# --------------------------------------------------------------------------- #
# Figures
def _style():
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9,
                         "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})


def fig_acceptance(curves, coefs, path):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    cv = curves[curves.scope == "all_rounds"]
    for ax, var, xl in [(axes[0], "x_res", "Offered share $-$ SPE reservation (share of pie)"),
                        (axes[1], "realized", "Offered share to responder")]:
        for pop in POPS:
            c = cv[(cv.population == pop) & (cv.xvar == var)].sort_values("x_mid")
            c = c[c.n >= 15]
            if c.empty:
                continue
            ax.plot(c.x_mid, c.p_accept, color=COLORS[pop], lw=1.6, marker=MARKERS[pop],
                    ms=4, label=pop, mec="white", mew=0.5)
            ax.fill_between(c.x_mid, c.lo, c.hi, color=COLORS[pop], alpha=0.12, lw=0)
        ax.set_xlabel(xl)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
    axes[0].axvline(0, color="#555", lw=0.8, ls="--")
    axes[0].text(0.01, 0.03, "SPE rule:\nreject | accept", fontsize=7, color="#555")
    axes[0].set_xlim(-0.45, 0.45)
    axes[1].axvline(0.5, color="#555", lw=0.8, ls=":")
    axes[1].set_xlim(0.0, 0.75)
    axes[0].set_ylabel("P(accept)")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("(a) relative to the SPE reservation", loc="left")
    axes[1].set_title("(b) relative to the raw split", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png")
    plt.close(fig)


SHORT = {"P1 non-reasoning": "P1\nnon-reas.", "P1 o3-mini": "P1\no3-mini",
         "P2 non-reasoning": "P2\nnon-reas.", "P2 reasoning": "P2\nreas.",
         "Humans (single-opp.)": "Human\nsingle", "Humans (multi-opp.)": "Human\nmulti"}


def fig_payoff(by_class, opt, path):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    pops = [p for p in POPS if p in set(by_class.bob_pop)]
    x = np.arange(len(pops))
    for j, (cls, col, mk) in enumerate([("SPE-consistent (+-5%)", "#257de0", "o"),
                                        ("other", "#9c9c9c", "s")]):
        for i, p in enumerate(pops):
            r = by_class[(by_class.bob_pop == p) & (by_class.open_class == cls)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(i + (j - 0.5) * 0.28, r.alice_adv, yerr=[[r.alice_adv - r.lo], [r.hi - r.alice_adv]],
                        fmt=mk, color=col, ms=5, lw=1.2, capsize=0,
                        label=("SPE-consistent opening ($\\pm$5%)" if cls != "other" else "other opening") if i == 0 else None)
    ax.axhline(0, color="#555", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[p] for p in pops], fontsize=7)
    ax.set_ylabel("Alice realized share $-$ SPE share")
    ax.set_title("(a) realized Alice payoff, by responder", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)

    ax = axes[1]
    o = opt[opt.spec == "linear"].set_index("population")
    pops2 = [p for p in POPS if p in o.index]
    x = np.arange(len(pops2))
    ax.bar(x - 0.18, o.loc[pops2, "e_payoff_spe_offer"], 0.34, color="#257de0", label="open with SPE claim $p^*$")
    ax.bar(x + 0.18, o.loc[pops2, "e_payoff_opt_offer"], 0.34, color="#f47230", label="open with empirical best response")
    for i, p in enumerate(pops2):
        ax.text(i + 0.18, o.loc[p, "e_payoff_opt_offer"] + 0.01,
                f"+{o.loc[p, 'gain_opt_minus_spe']:.2f}", ha="center", fontsize=6.5, color="#333")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[p] for p in pops2], fontsize=7)
    ax.set_ylabel("Expected Alice share")
    ax.set_title("(b) SPE opening vs empirical best response", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    ax.set_ylim(0, max(o.e_payoff_opt_offer) * 1.25)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw figures from the CSVs already in OUT")
    a = ap.parse_args()
    B = a.boot
    os.makedirs(OUT, exist_ok=True)
    if a.figures_only:
        os.makedirs(f"{OUT}/figures", exist_ok=True)
        fig_acceptance(pd.read_csv(f"{OUT}/acceptance_curves_binned.csv"),
                       pd.read_csv(f"{OUT}/acceptance_summary.csv"),
                       f"{OUT}/figures/acceptance_curves_vs_spe")
        fig_payoff(pd.read_csv(f"{OUT}/payoff_spe_vs_other_by_opponent.csv"),
                   pd.read_csv(f"{OUT}/optimal_opening_vs_spe.csv"),
                   f"{OUT}/figures/payoff_by_opponent")
        return
    G, prop, R = load()
    print("games per dataset:", G.groupby("tag").size().to_dict(),
          "configs:", G.config.nunique())

    offers, op = opening_offers(prop, G, B)
    offers.to_csv(f"{OUT}/opening_offers_by_agent.csv", index=False)
    curves, coefs = acceptance_curves(R, B)
    curves.to_csv(f"{OUT}/acceptance_curves_binned.csv", index=False)
    coefs.to_csv(f"{OUT}/acceptance_summary.csv", index=False)
    GG, by_pop, by_class, by_side, ranks = delay_payoff(G, op, B)
    by_pop.to_csv(f"{OUT}/delay_payoff_by_population.csv", index=False)
    by_class.to_csv(f"{OUT}/payoff_spe_vs_other_by_opponent.csv", index=False)
    by_side.to_csv(f"{OUT}/payoff_by_spe_side.csv", index=False)
    ranks.to_csv(f"{OUT}/agent_realized_share_ranks.csv", index=False)
    opt, opt_detail = optimal_offers(R, GG, B)
    opt.to_csv(f"{OUT}/optimal_opening_vs_spe.csv", index=False)
    opt_detail.to_csv(f"{OUT}/optimal_opening_by_dpair.csv", index=False)
    lad, lad_reg, lad_acc = ladder(GG, op, R, B)
    lad.to_csv(f"{OUT}/ladder_descriptive.csv", index=False)
    lad_reg.to_csv(f"{OUT}/ladder_regressions.csv", index=False)
    lad_acc.to_csv(f"{OUT}/ladder_acceptance.csv", index=False)

    os.makedirs(f"{OUT}/figures", exist_ok=True)
    fig_acceptance(curves, coefs, f"{OUT}/figures/acceptance_curves_vs_spe")
    fig_payoff(by_class, opt, f"{OUT}/figures/payoff_by_opponent")

    meta = dict(n_games=G.groupby("tag").size().to_dict(), n_configs=int(G.config.nunique()),
                n_responses=int(len(R)), n_offers=int(len(prop)), boot=B,
                tolerances=dict(at_spe=AT_SPE, near_spe=NEAR_SPE))
    json.dump(meta, open(f"{OUT}/run_meta.json", "w"), indent=2)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    for name, df in [("acceptance", coefs), ("opt", opt), ("by_class", by_class),
                     ("ladder_reg", lad_reg), ("ladder_acc", lad_acc)]:
        print(f"\n== {name}\n", df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
