"""Anchor stability with one unified Human agent.
Identical to analyze/anchor_stability.py except that the two human cohorts
(agents human, human-phase2) are merged into ONE focal/opponent agent "Human", which
then spans both phases (like an anchor). K4 (cohort contrast) is dropped; added
specs PHASE-Human / FULL-Human split Human by phase again (isolating its linking role).
Output: output/unified_human/anchor_stability/
"""
"""
Anchor stability across the two LLM collection phases.

The pooled self-gain table (Table self_gain; analyze/unified_paper_tables.py)
places Phase-1 (Apr 2025, Data/llm_vs_llm), Phase-2 (Jul 2026, Data/llm_vs_llm_v2)
and the two human cohorts on one scale. The four anchor models present in both
phases (gpt-4o, gpt-4o-mini, llama-3.3-70b, o3-mini) enter as ONE dummy each
across phases, and the paper specification has NO phase intercept. This script
checks whether that linking is stable.

Part 1 — anchor stability table (descriptive, per anchor x family x role):
  phase-2 minus phase-1 difference of the anchor's outcomes, estimated
    (A) on anchor-vs-anchor games only, y ~ phase + opponent FE + game-parameter
        main effects  [primary: same opponents, same configuration space]
    (B) as (A) but with full configuration fixed effects (only configurations
        observed in both phases contribute)  [strict overlap check]
    (C) all opponents, y ~ phase + game parameters, no opponent FE
        [raw; confounded by the opponent-pool change — shown for contrast]
  Outcomes: role self-gain, efficiency, and a behaviour measure per family
  (bargaining: Alice's opening claim share, immediate agreement; negotiation:
  agreement on an offer; persuasion: deal rate). SEs clustered by configuration.
  Benjamini-Hochberg q-values over the primary (A) tests.

Part 2 — leave-one-anchor-out (LOAO) for the Table self_gain regression
(self-gain ~ focal FE + opponent FE + game parameters, config-clustered SEs):
  FULL         paper specification (reproduces output/two_phase_unified/unified_table6.csv)
  PHASE        FULL + phase intercept (then the anchors alone identify the
               cross-phase scale)
  FULL-k/PHASE-k  anchor k split into two agents k@p1 / k@p2 (k no longer links)
  W1 / W2      within-phase fits (Phase 1 + single-opponent humans; Phase 2 +
               multi-opponent humans)
  For each spec: Spearman with FULL over the common agents, max rank change,
  max coefficient change (re-centred on the common-agent mean), and contrasts
  with 95% CIs (cross-phase ones depend on linking; within-phase ones do not).
  The split-anchor coefficients k@p2 - k@p1 give a regression-based anchor drift:
  absolute (FULL-k) and relative to the other three anchors (PHASE-k).

Fairness is deliberately out of scope (revision plan, 3 Nov 2026).

Outputs: output/anchor_stability/*.csv + summary.json
Usage:   python analyze/anchor_stability.py
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(__file__))
from interactions_ci import PARAMS_PER_FAMILY  # noqa: E402
from unified_paper_tables import load_pool  # noqa: E402

warnings.simplefilter("ignore")

OUT = "output/unified_human/anchor_stability"
FAMILIES = ["bargaining", "negotiation", "persuasion"]
ROLES = ["alice", "bob"]
BASE = "gpt-4o"
ANCHORS = ["gpt-4o", "gpt-4o-mini", "llama-33-70b", "o3-mini"]
P1_ONLY = ["claude-3-5-sonnet-v2@20241022", "claude-3-7-sonnet@20250219",
           "gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash",
           "gemini-2.0-flash-lite", "grok-2-1212", "llama-3.1-405b-instruct-maas",
           "mistral-large-2411"]
# Full-reasoning Phase-2-only arms (the paper's "full-reasoning" group; the
# 512-token Gemini-2.5-Flash arm is excluded, as in the paper's §4.3).
REASON_NEW = ["g31-pro-high", "g31-pro-low", "g35-flash-high", "g35-flash-low",
              "g25-flash-default", "gpt-54-mini", "gpt-54-nano"]
NONREASON_NEW = ["g25-flash-t0", "g35-flash-t0", "g25-flash-lite"]
PHASE_OF = {"old": 1, "human": 1, "new": 2, "comp": 2}


# ----------------------------------------------------------------------------- data
def prep(fam):
    d = load_pool(fam)
    for _c in ("f1", "f2"):
        d.loc[d[_c].isin(["human", "human-phase2"]), _c] = "Human"
    d["phase"] = d.corpus.map(PHASE_OF).astype(int)
    feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
    # behaviour measures (computed before params are stringified)
    if fam == "bargaining":
        d["open_claim"] = (pd.to_numeric(d.first_round_offer_alice_gain, errors="coerce") /
                           pd.to_numeric(d.game_args_money_to_divide, errors="coerce"))
        d["immediate_agree"] = (pd.to_numeric(d.rounds_played, errors="coerce") == 1).astype(float)
    elif fam == "negotiation":
        d["offer_deal"] = (d.result.astype(str) == "AcceptOffer").astype(float)
    else:
        deal_cols = [c for c in d.columns if c.startswith("round_") and c.endswith("_deal")]
        deals = d[deal_cols].apply(lambda s: s.map(
            lambda v: np.nan if pd.isna(v) else float(str(v) in ("True", "1", "1.0"))))
        d["deal_rate"] = deals.mean(axis=1)
    for c in feats:
        d[c] = d[c].astype(str)
    d["cfg"] = d[feats].agg("|".join, axis=1)
    return d, feats


def param_terms(dd, feats):
    return [f"C(Q('{c}'))" for c in feats if dd[c].nunique() > 1]


# -------------------------------------------------------------- Part 1: descriptive
def behaviour_outcomes(fam, role):
    if fam == "bargaining":
        return (["open_claim"] if role == "alice" else []) + ["immediate_agree"]
    return ["offer_deal"] if fam == "negotiation" else ["deal_rate"]


def phase_diff(sub, y, feats, opp_fe, cfg_fe):
    dd = sub.dropna(subset=[y]).copy()
    if dd.phase.nunique() < 2:
        return None
    terms = ["C(phase)"]
    if opp_fe and dd.opp.nunique() > 1:
        terms.append("C(opp)")
    terms += ["C(cfg)"] if cfg_fe else param_terms(dd, feats)
    m = smf.ols(f"Q('{y}') ~ " + " + ".join(terms), data=dd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["cfg"]})
    k = "C(phase)[T.2]"
    both = dd.groupby("cfg").phase.nunique()
    return {"diff": m.params[k], "se": m.bse[k], "p": m.pvalues[k],
            "n_p1": int((dd.phase == 1).sum()), "n_p2": int((dd.phase == 2).sum()),
            "mean_p1": dd.loc[dd.phase == 1, y].mean(), "mean_p2": dd.loc[dd.phase == 2, y].mean(),
            "n_cfg_both": int((both == 2).sum()), "n_cfg": int(len(both))}


def part1(fam, d, feats):
    llm = d[d.corpus.isin(["old", "new"])]
    rows = []
    for role in ROLES:
        mcol, ocol = ("f1", "f2") if role == "alice" else ("f2", "f1")
        outs = [f"{role}_self_gain", "efficiency"] + behaviour_outcomes(fam, role)
        for a in ANCHORS:
            sub = llm[llm[mcol] == a].rename(columns={ocol: "opp"})
            variants = {"A_anchor_opps_paramFE": (sub[sub.opp.isin(ANCHORS)], True, False),
                        "B_anchor_opps_configFE": (sub[sub.opp.isin(ANCHORS)], True, True),
                        "C_all_opps_raw": (sub, False, False)}
            for y in outs:
                for vname, (s, ofe, cfe) in variants.items():
                    r = phase_diff(s, y, feats, ofe, cfe)
                    if r is None:
                        continue
                    scale = 100 if y in (f"{role}_self_gain", "efficiency", "open_claim",
                                         "immediate_agree", "offer_deal", "deal_rate") else 1
                    rows.append({"family": fam, "role": role, "anchor": a, "outcome": y,
                                 "variant": vname, "diff_pp": r["diff"] * scale,
                                 "ci_lo": (r["diff"] - 1.96 * r["se"]) * scale,
                                 "ci_hi": (r["diff"] + 1.96 * r["se"]) * scale,
                                 "se_pp": r["se"] * scale, "p": r["p"],
                                 "mean_p1": r["mean_p1"] * scale, "mean_p2": r["mean_p2"] * scale,
                                 "n_p1": r["n_p1"], "n_p2": r["n_p2"],
                                 "n_cfg_both_phases": r["n_cfg_both"], "n_cfg": r["n_cfg"]})
    return rows


# ------------------------------------------------------------------ Part 2: LOAO
def fit_spec(d, feats, role, split=(), phase_fe=False, corpora=None):
    dd = d if corpora is None else d[d.corpus.isin(corpora)]
    metric = f"{role}_self_gain"
    mcol, ocol = ("f1", "f2") if role == "alice" else ("f2", "f1")
    dd = dd[[metric, mcol, ocol, "phase", "cfg"] + feats].dropna(subset=[metric]).copy()
    dd = dd.rename(columns={mcol: "focal", ocol: "opp"})
    for k in split:
        for col in ("focal", "opp"):
            msk = dd[col] == k
            dd.loc[msk, col] = k + "@p" + dd.loc[msk, "phase"].astype(str)
    base = BASE if BASE in set(dd.focal) else f"{BASE}@p1"
    obase = BASE if BASE in set(dd.opp) else f"{BASE}@p1"
    terms = [f"C(focal, Treatment('{base}'))", f"C(opp, Treatment('{obase}'))"]
    if phase_fe:
        terms.append("C(phase)")
    terms += param_terms(dd, feats)
    m = smf.ols(f"Q('{metric}') ~ " + " + ".join(terms), data=dd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["cfg"]})
    pre = f"C(focal, Treatment('{base}'))[T."
    names = [n for n in m.params.index if n.startswith(pre)]
    agents = [base] + [n[len(pre):-1] for n in names]
    coef = pd.Series([0.0] + [m.params[n] * 100 for n in names], index=agents)
    V = pd.DataFrame(0.0, index=agents, columns=agents)
    V.loc[agents[1:], agents[1:]] = m.cov_params().loc[names, names].values * 1e4
    rank_def = np.linalg.matrix_rank(m.model.exog) < m.model.exog.shape[1]
    ph = (m.params.get("C(phase)[T.2]", np.nan) * 100, m.bse.get("C(phase)[T.2]", np.nan) * 100)
    n = dd.focal.value_counts()
    return {"coef": coef, "V": V, "phase": ph, "rank_deficient": bool(rank_def), "n": n}


def contrast(fit, plus, minus):
    plus = [a for a in plus if a in fit["coef"].index]
    minus = [a for a in minus if a in fit["coef"].index]
    if not plus or not minus:
        return (np.nan, np.nan)
    w = pd.Series(0.0, index=fit["coef"].index)
    w[plus] += 1 / len(plus)
    w[minus] -= 1 / len(minus)
    est = float(w @ fit["coef"])
    se = float(np.sqrt(w @ fit["V"] @ w))
    return est, se


def compare(full, other):
    common = [a for a in full["coef"].index if a in other["coef"].index]
    f, o = full["coef"][common], other["coef"][common]
    rf, ro = f.rank(ascending=False), o.rank(ascending=False)
    rc = (ro - rf).abs()
    fc, oc = f - f.mean(), o - o.mean()
    dc = (oc - fc).abs()
    rho = spearmanr(f, o).correlation
    llm = [a for a in common if not a.lower().startswith("human")]
    rho_llm = spearmanr(f[llm], o[llm]).correlation if len(llm) > 2 else np.nan
    return {"n_common": len(common), "spearman": rho, "spearman_llm_only": rho_llm,
            "max_rank_change": int(rc.max()), "max_rank_change_agent": rc.idxmax(),
            "max_coef_change_pp": float(dc.max()), "max_coef_change_agent": dc.idxmax(),
            "mean_abs_coef_change_pp": float(dc.mean())}


def part2(fam, d, feats):
    coef_rows, cmp_rows, con_rows, drift_rows, phase_rows = [], [], [], [], []
    for role in ROLES:
        specs = {"FULL": dict(), "PHASE": dict(phase_fe=True),
                 "W1": dict(corpora=["old", "human"]), "W2": dict(corpora=["new", "comp"])}
        specs["FULL-Human"] = dict(split=("Human",))
        specs["PHASE-Human"] = dict(split=("Human",), phase_fe=True)
        for k in ANCHORS:
            specs[f"FULL-{k}"] = dict(split=(k,))
            specs[f"PHASE-{k}"] = dict(split=(k,), phase_fe=True)
        fits = {s: fit_spec(d, feats, role, **kw) for s, kw in specs.items()}
        full = fits["FULL"]
        # top agents in FULL (LLM only) for the "top-vs-top" contrast
        fc = full["coef"]
        top_p2 = fc[REASON_NEW + NONREASON_NEW + ["g25-flash-t512"]].idxmax()
        top_p1 = fc[P1_ONLY].idxmax()
        contrasts = {
            "K1 P2 full-reasoning (new) - P1-only": (REASON_NEW, P1_ONLY, True),
            "K2 P2 non-reasoning (new) - P1-only": (NONREASON_NEW, P1_ONLY, True),
            f"K3 best P2 arm ({top_p2}) - best P1 model ({top_p1})": ([top_p2], [top_p1], True),
            "K5 P2 full-reasoning - P2 non-reasoning (within P2)": (REASON_NEW, NONREASON_NEW, False),
        }
        for s, fit in fits.items():
            for a, c in fit["coef"].items():
                coef_rows.append({"family": fam, "role": role, "spec": s, "agent": a,
                                  "coef_pp": c, "se_pp": float(np.sqrt(fit["V"].loc[a, a])),
                                  "n": int(fit["n"].get(a, 0)),
                                  "rank": int(fit["coef"].rank(ascending=False)[a])})
            phase_rows.append({"family": fam, "role": role, "spec": s,
                               "phase_intercept_pp": fit["phase"][0],
                               "phase_intercept_se": fit["phase"][1],
                               "rank_deficient": fit["rank_deficient"]})
            if s != "FULL":
                cmp_rows.append({"family": fam, "role": role, "spec": s, **compare(full, fit)})
            for cname, (plus, minus, cross) in contrasts.items():
                est, se = contrast(fit, plus, minus)
                if cross and s in ("W1", "W2"):
                    est, se = np.nan, np.nan
                con_rows.append({"family": fam, "role": role, "spec": s,
                                 "contrast": cname.split(" ")[0], "label": cname,
                                 "cross_phase": cross, "est_pp": est, "se_pp": se,
                                 "ci_lo": est - 1.96 * se, "ci_hi": est + 1.96 * se})
        for k in ANCHORS:
            for s in (f"FULL-{k}", f"PHASE-{k}"):
                est, se = contrast(fits[s], [f"{k}@p2"], [f"{k}@p1"])
                drift_rows.append({"family": fam, "role": role, "anchor": k,
                                   "spec": s.split("-")[0],
                                   "meaning": ("absolute shift (no phase intercept)" if s.startswith("FULL")
                                               else "shift relative to the other 3 anchors"),
                                   "drift_pp": est, "se_pp": se, "ci_lo": est - 1.96 * se,
                                   "ci_hi": est + 1.96 * se,
                                   "z": est / se if se else np.nan})
    return coef_rows, cmp_rows, con_rows, drift_rows, phase_rows


def main():
    os.makedirs(OUT, exist_ok=True)
    P1, C, CMP, CON, DR, PH = [], [], [], [], [], []
    for fam in FAMILIES:
        d, feats = prep(fam)
        print(f"[{fam}] rows: " + ", ".join(f"{c}={n}" for c, n in d.corpus.value_counts().items()),
              flush=True)
        P1 += part1(fam, d, feats)
        c, cmp_, con, dr, ph = part2(fam, d, feats)
        C += c; CMP += cmp_; CON += con; DR += dr; PH += ph
    p1 = pd.DataFrame(P1)
    prim = p1.variant == "A_anchor_opps_paramFE"
    p1["q_bh_primary"] = np.nan
    p1.loc[prim, "q_bh_primary"] = multipletests(p1.loc[prim, "p"], method="fdr_bh")[1]
    p1.to_csv(f"{OUT}/anchor_stability_table.csv", index=False)
    pd.DataFrame(C).to_csv(f"{OUT}/loao_coefficients.csv", index=False)
    cmp_ = pd.DataFrame(CMP)
    cmp_.to_csv(f"{OUT}/loao_rank_comparison.csv", index=False)
    con = pd.DataFrame(CON)
    full_con = con[con.spec == "FULL"].set_index(["family", "role", "contrast"])
    con["full_est_pp"] = [full_con.loc[(r.family, r.role, r.contrast), "est_pp"] for r in con.itertuples()]
    con["sign_flip_vs_full"] = np.sign(con.est_pp) != np.sign(con.full_est_pp)
    sig = lambda lo, hi: (lo > 0) | (hi < 0)  # noqa: E731
    con["significant"] = sig(con.ci_lo, con.ci_hi)
    con["full_significant"] = [bool(full_con.loc[(r.family, r.role, r.contrast)].pipe(
        lambda x: x.ci_lo > 0 or x.ci_hi < 0)) for r in con.itertuples()]
    flags = ["sign_flip_vs_full", "significant"]
    con[flags] = con[flags].astype(object)
    con.loc[con.est_pp.isna(), flags] = np.nan
    con.to_csv(f"{OUT}/loao_contrasts.csv", index=False)
    dr = pd.DataFrame(DR)
    dr.to_csv(f"{OUT}/anchor_regression_drift.csv", index=False)
    ph = pd.DataFrame(PH)
    ph.to_csv(f"{OUT}/phase_intercepts.csv", index=False)

    # reproduction check against the paper table
    rep = {}
    try:
        t6 = pd.read_csv("output/unified_human/item1/unified_table6_human.csv")
        cf = pd.DataFrame(C)
        cf = cf[cf.spec == "FULL"].merge(t6, on=["family", "role", "agent"], suffixes=("", "_paper"))
        rep = {"n_matched": int(len(cf)),
               "max_abs_coef_diff_pp": float((cf.coef_pp - cf.coef).abs().max())}
    except FileNotFoundError:
        pass

    loao = cmp_[cmp_.spec.str.match(r"^(FULL|PHASE)-(gpt|llama|o3)")]
    summ = {
        "reproduction_vs_unified_table6": rep,
        "loao_spearman_min": float(loao.spearman.min()),
        "loao_spearman_median": float(loao.spearman.median()),
        "loao_max_rank_change": int(loao.max_rank_change.max()),
        "phase_spec_spearman_min": float(cmp_[cmp_.spec == "PHASE"].spearman.min()),
        "within_phase_spearman_min": float(cmp_[cmp_.spec.isin(["W1", "W2"])].spearman.min()),
        "contrast_sign_flips_loao": int(con[con.spec.str.match(r"^(FULL|PHASE)-(gpt|llama|o3)")]
                                        .sign_flip_vs_full.fillna(False).astype(bool).sum()),
        "primary_tests": int(prim.sum()),
        "primary_sig_q05": int((p1.q_bh_primary < 0.05).sum()),
    }
    with open(f"{OUT}/summary.json", "w") as fh:
        json.dump(summ, fh, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
