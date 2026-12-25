"""Same-opponent human vs LLM self-gain contrasts with common weights.

Question. In the multi-opponent human cohort (human_vs_llm_v2) every human game is
against one of the 13 Phase-2 arms that were servable in the competition. The
Phase-2 LLM corpus (llm_vs_llm_v2) contains games of all 15 Phase-2 focal arms
against those SAME 13 arms on the SAME configuration grid. This script compares
humans with each LLM arm only against the same opponent, within family x role.

Estimators (self-gain x 100, i.e. percentage points of the role's metric):

 (A) Config-adjusted opponent-specific contrasts (primary). Per family x role, on
     all games whose opponent is one of the 13 arms:
         y = mu[focal, opponent] + gamma[configuration] + e
     with a free mean for EVERY focal x opponent pair (so focal-agent x opponent
     interactions are unrestricted, unlike the paper's additive focal + opponent
     fixed effects) and configuration fixed effects (configuration = the full
     parameter vector the paper's regressions use). Opponent-specific contrast
     Delta(L, A) = mu[human, A] - mu[L, A]; the pooled contrast uses explicit
     COMMON weights pi_A = share of the human games (this subset, family, role)
     played against A, identical for every LLM arm:
         Delta(L) = sum_A pi_A Delta(L, A).
     Every focal arm is observed against every opponent, so no pair cell is
     extrapolated; configuration effects are assumed additive (checked by (B)).
     Standard errors: cluster-robust by configuration. Within a family x role a
     participant contributes at most one game (first game per family; Prolific
     participants play one game), so participant clustering is nested in the
     game level there.

 (B) Exact-cell check (non-parametric). Cells = (configuration, opponent). For
     every human game's cell, the LLM benchmark is the equal-weight mean over
     the LLM arms observed in that exact cell (the "LLM field"); the contrast is
     the human-count-weighted mean of (human mean - field mean) over cells with
     at least one LLM game. Unmatched cells are dropped and their share reported.
     95% CI: cluster bootstrap over configurations (B draws).

Interactions. (i) Joint Wald test (config-clustered) that the human-minus-LLM-
field contrast is the same against all 13 opponents, i.e. that the human x
opponent interaction relative to the LLM arms is zero (12 df). (ii) The same
test for every LLM arm against the others, for reference (how unusual are
humans in their opponent-dependence?).

Ranks are reported only as supporting summaries: the human position among the
16 focal agents on the common weights, and the number of LLM arms whose
contrast CI lies entirely above / below / around zero.

Sensitivity subsets of the human games, from columns of the released
human_vs_llm_v2 games tables (HF EilamSha/GLEE; --release): all; Prolific only
and public competition only (human_source); first game overall, i.e. the
participant's first game in the released data (human_game_order == 1); excluding
the six arm-pinned Prolific studies (pinned_study); Prolific randomised-allocation
studies only. The LLM data are the same in every subset.

Reference: the single-opponent cohort (human_vs_llm vs gemini-1.5-flash) against
the Phase-1 LLM arms facing the same opponent (estimators A and B with one
opponent).

Usage: python analyze/human_same_opponent.py [--B 2000] [--part main|cohort1|all]
Outputs: output/human_same_opponent/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analyze"))
from interactions_ci import PARAMS_PER_FAMILY, load_family  # noqa: E402

OUT = REPO / "output" / "human_same_opponent"
RELEASE = "hf://datasets/EilamSha/GLEE"  # or a local copy of the dataset
SOURCE_NAME = {"prolific": "prolific", "web": "public"}


def release_flags(release):
    """game_id -> source, first game overall, pinned study (human_vs_llm_v2 games tables)."""
    cols = ["game_id", "human_source", "human_game_order", "pinned_study"]
    g = pd.concat([pd.read_parquet(f"{release}/data/human_vs_llm_v2/{fam}/games.parquet", columns=cols)
                   .assign(family=fam) for fam in FAMS], ignore_index=True).set_index("game_id")
    return pd.DataFrame({"family": g.family, "source": g.human_source.map(SOURCE_NAME),
                         "first_game_overall": g.human_game_order.eq(1),
                         "pinned_study": g.pinned_study.astype(bool)})
FAMS = ["bargaining", "negotiation", "persuasion"]
ROLES = ["alice", "bob"]
ROLE_NAME = {("bargaining", "alice"): "Alice", ("bargaining", "bob"): "Bob",
             ("negotiation", "alice"): "seller", ("negotiation", "bob"): "buyer",
             ("persuasion", "alice"): "seller", ("persuasion", "bob"): "buyer"}
HUMAN = "HUMAN"
SEED = 20261129


def short(m):
    return str(m).split("/")[-1]


def load(fam, tag):
    d = load_family(fam, str(REPO / f"output/configs/{tag}_{fam}_with_stats.csv"))
    feats = [c for c in PARAMS_PER_FAMILY[fam] if c in d.columns]
    d["config"] = d[feats].astype(str).agg("|".join, axis=1)
    d["f1"] = d.player_1_args_model_name.map(short)
    d["f2"] = d.player_2_args_model_name.map(short)
    return d


def long_rows(d, role, keep_focal=None):
    focal, opp = (d.f1, d.f2) if role == "alice" else (d.f2, d.f1)
    r = pd.DataFrame({"y": (d[f"{role}_self_gain"] * 100).values, "focal": focal.values,
                      "opp": opp.values, "config": d.config.values})
    r["game_id"] = d.game_id.astype(str).values
    if keep_focal is not None:
        r = r[r.focal == keep_focal]
    return r.reset_index(drop=True)


# ------------------------------------------------------------- estimator A --
def fit_pairs(H, L):
    """OLS y ~ 0 + pair + config FE, config-clustered. Returns (params, cov, pairs)."""
    D = pd.concat([H.assign(focal=HUMAN), L], ignore_index=True)
    D["pair"] = D.focal + "@" + D.opp
    m = smf.ols("y ~ 0 + C(pair) + C(config)", data=D).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(D.config)[0]})
    names = [n for n in m.params.index if n.startswith("C(pair)[")]
    idx = {n[len("C(pair)["):-1]: list(m.params.index).index(n) for n in names}
    return m.params.values, m.cov_params().values, idx, D


def lincomb(params, cov, vec):
    est = float(vec @ params)
    se = float(np.sqrt(vec @ cov @ vec))
    return est, se


def estimator_a(H, L):
    """Per-arm pooled contrasts (common weights), per-opponent contrasts vs field,
    and the interaction tests."""
    opps = sorted(set(H.opp))
    L = L[L.opp.isin(opps)]
    arms = sorted(set(L.focal))
    params, cov, idx, D = fit_pairs(H, L)
    k = len(params)
    pi = H.opp.value_counts(normalize=True).reindex(opps).fillna(0).values

    def e(focal, opp):
        v = np.zeros(k); v[idx[f"{focal}@{opp}"]] = 1; return v

    z = stats.norm.ppf(0.975)
    df_g = D.config.nunique() - 1
    rows = []
    for L_arm in arms:
        v = sum(pi[j] * (e(HUMAN, A) - e(L_arm, A)) for j, A in enumerate(opps))
        est, se = lincomb(params, cov, v)
        rows.append({"comparison": L_arm, "delta_pp": est, "se": se,
                     "ci_lo": est - z * se, "ci_hi": est + z * se})
    # field = equal-weight average of the LLM arms
    vf = sum(pi[j] * (e(HUMAN, A) - np.mean([e(a, A) for a in arms], axis=0))
             for j, A in enumerate(opps))
    est, se = lincomb(params, cov, vf)
    rows.append({"comparison": "LLM field (mean of arms)", "delta_pp": est, "se": se,
                 "ci_lo": est - z * se, "ci_hi": est + z * se})
    arm_df = pd.DataFrame(rows)

    # common-weight level of each focal agent -> supporting rank among 16 agents
    levels = {f: float(sum(pi[j] * e(f, A) for j, A in enumerate(opps)) @ params)
              for f in arms + [HUMAN]}
    lv = pd.Series(levels).rank(ascending=False)
    human_rank = int(lv[HUMAN])

    # per-opponent contrasts vs field and vs each arm
    opp_rows, dvecs = [], []
    for A in opps:
        vA = e(HUMAN, A) - np.mean([e(a, A) for a in arms], axis=0)
        est, se = lincomb(params, cov, vA)
        dvecs.append(vA)
        above = below = 0
        for a in arms:
            ea, sa = lincomb(params, cov, e(HUMAN, A) - e(a, A))
            above += (ea + z * sa) < 0
            below += (ea - z * sa) > 0
        lv_A = pd.Series({f: float(e(f, A) @ params) for f in arms + [HUMAN]}).rank(ascending=False)
        opp_rows.append({"opponent": A, "human_games": int((H.opp == A).sum()),
                         "weight_pi": float(pi[opps.index(A)]),
                         "delta_vs_field_pp": est, "ci_lo": est - z * se, "ci_hi": est + z * se,
                         "arms_sig_above_human": int(above), "arms_sig_below_human": int(below),
                         "human_rank_of_16_vs_this_opp": int(lv_A[HUMAN])})
    opp_df = pd.DataFrame(opp_rows)

    def wald_equal(vecs):
        Dm = np.array(vecs)
        C = Dm[1:] - Dm[:-1]
        d = C @ params
        V = C @ cov @ C.T
        q = len(d)
        if q == 0:
            return float("nan"), 0, float("nan"), float("nan")
        stat = float(d @ np.linalg.pinv(V) @ d)
        F = stat / q
        return stat, q, float(stats.chi2.sf(stat, q)), float(stats.f.sf(F, q, df_g))

    stat, q, p_chi, p_f = wald_equal(dvecs)
    inter = {"human_x_opponent_wald_chi2": stat, "df": q, "p_chi2": p_chi, "p_F_small_sample": p_f,
             "delta_vs_field_range_pp": [float(opp_df.delta_vs_field_pp.min()),
                                         float(opp_df.delta_vs_field_pp.max())]}
    # the same test for each LLM arm vs the remaining arms, for reference
    llm_p = {}
    for a in arms:
        others = [b for b in arms if b != a]
        vecs = [e(a, A) - np.mean([e(b, A) for b in others], axis=0) for A in opps]
        llm_p[a] = wald_equal(vecs)[2]
    inter["llm_arm_x_opponent_p_chi2"] = llm_p
    inter["llm_arms_with_p_lt_0.05"] = int(sum(p < 0.05 for p in llm_p.values()))
    summary = {"human_rank_of_16_common_weights": human_rank,
               "arms_sig_above_human": int((arm_df.iloc[:-1].ci_hi < 0).sum()),
               "arms_sig_below_human": int((arm_df.iloc[:-1].ci_lo > 0).sum()),
               "arms_indistinguishable": int(((arm_df.iloc[:-1].ci_lo <= 0) &
                                              (arm_df.iloc[:-1].ci_hi >= 0)).sum()),
               "n_human": len(H), "n_llm": len(L), "n_configs": int(D.config.nunique())}
    return arm_df, opp_df, inter, summary


# ------------------------------------------------------------- estimator B --
def estimator_b(H, L, B, rng):
    L = L[L.opp.isin(set(H.opp))]
    h = H.groupby(["config", "opp"]).y.agg(nH="size", yH="mean").reset_index()
    l = (L.groupby(["config", "opp", "focal"]).y.mean().reset_index()
           .groupby(["config", "opp"]).agg(yF=("y", "mean"), k=("focal", "nunique")).reset_index())
    m = h.merge(l, on=["config", "opp"], how="left")
    matched = m[m.yF.notna()]
    cfgs = sorted(set(matched.config))
    ci = {c: i for i, c in enumerate(cfgs)}
    a = np.zeros(len(cfgs)); b = np.zeros(len(cfgs))
    np.add.at(a, matched.config.map(ci).values, (matched.nH * (matched.yH - matched.yF)).values)
    np.add.at(b, matched.config.map(ci).values, matched.nH.values)
    est = a.sum() / b.sum()
    W = rng.multinomial(len(cfgs), np.full(len(cfgs), 1 / len(cfgs)), size=B).astype(float)
    bs = (W @ a) / (W @ b)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"exact_cell_delta_vs_field_pp": est, "ci_lo": lo, "ci_hi": hi,
            "human_games_matched": int(b.sum()), "human_games": len(H),
            "matched_share": b.sum() / len(H),
            "median_llm_arms_per_matched_cell": float(matched.k.median())}


# -------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--part", choices=["main", "cohort1", "all"], default="all")
    ap.add_argument("--release", default=str(RELEASE), help="HF release root (local path or hf://datasets/EilamSha/GLEE)")
    ap.add_argument("--out", default=str(REPO / "output" / "human_same_opponent"))
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    man = release_flags(args.release)

    arm_all, opp_all, inter_all, sens, cov_rows, cell_rows = [], [], {}, [], [], []
    for fam in (FAMS if args.part in ("main", "all") else []):
        Hd, Ld = load(fam, "human_vs_llm_v2"), load(fam, "llm_vs_llm_v2")
        missing = set(man[man.family == fam].index) - set(Hd.game_id.astype(str))
        if missing:
            print(f"[{fam}] {len(missing)} released games absent from the with_stats table "
                  f"(dropped by the metric loader): {sorted(missing)}")
        for role in ROLES:
            H = long_rows(Hd, role, keep_focal="human-phase2")
            L = long_rows(Ld, role)
            L = L[L.opp.isin(set(H.opp))]
            H["source"] = H.game_id.map(man.source)
            H["fgo"] = H.game_id.map(man.first_game_overall).astype(bool)
            H["pinned"] = H.game_id.map(man.pinned_study).astype(bool)
            assert H.source.notna().all()
            # coverage: focal x opponent pair counts and exact-cell support
            pc = pd.concat([H.assign(focal=HUMAN), L]).groupby(["focal", "opp"]).size().unstack(fill_value=0)
            for A in pc.columns:
                hA = H[H.opp == A]
                LA = L[(L.opp == A) & L.config.isin(set(hA.config))]
                cov_rows.append({"family": fam, "role": ROLE_NAME[(fam, role)], "opponent": A,
                                 "human_games": len(hA), "human_configs": hA.config.nunique(),
                                 "llm_games_vs_opp": int(pc.loc[pc.index != HUMAN, A].sum()),
                                 "llm_games_per_arm_vs_opp_min": int(pc.loc[pc.index != HUMAN, A].min()),
                                 "human_games_in_cells_with_llm_games": int(hA.config.isin(set(LA.config)).sum()),
                                 "llm_arms_in_same_cells_median": float(
                                     LA.groupby("config").focal.nunique().median()) if len(LA) else 0.0})
            subsets = {"all": H, "prolific_only": H[H.source == "prolific"],
                       "public_only": H[H.source == "public"], "first_game_overall": H[H.fgo],
                       "excl_pinned_studies": H[~H.pinned],
                       "prolific_randomised_only": H[(H.source == "prolific") & ~H.pinned]}
            for name, Hs in subsets.items():
                base = {"family": fam, "role": ROLE_NAME[(fam, role)], "subset": name, "n_human": len(Hs),
                        "min_human_games_per_opp": int(Hs.opp.value_counts().reindex(sorted(set(H.opp))).fillna(0).min())}
                if len(Hs) < 40 or Hs.opp.nunique() < len(set(H.opp)):
                    base["note"] = "too sparse (n<40 or an opponent with no games); not estimated"
                    sens.append(base); continue
                arm_df, opp_df, inter, summ = estimator_a(Hs, L)
                bres = estimator_b(Hs, L, args.B, rng)
                fr = arm_df.iloc[-1]
                base.update({"field_delta_pp": fr.delta_pp, "ci_lo": fr.ci_lo, "ci_hi": fr.ci_hi,
                             **{k: summ[k] for k in ["human_rank_of_16_common_weights",
                                                     "arms_sig_above_human", "arms_sig_below_human",
                                                     "arms_indistinguishable"]},
                             "exact_cell_delta_pp": bres["exact_cell_delta_vs_field_pp"],
                             "exact_ci_lo": bres["ci_lo"], "exact_ci_hi": bres["ci_hi"],
                             "exact_matched_share": bres["matched_share"],
                             "human_x_opp_p": inter["p_chi2"]})
                sens.append(base)
                if name == "all":
                    for df in (arm_df, opp_df):
                        df.insert(0, "role", ROLE_NAME[(fam, role)]); df.insert(0, "family", fam)
                    arm_all.append(arm_df); opp_all.append(opp_df)
                    inter_all[f"{fam}/{ROLE_NAME[(fam, role)]}"] = {**inter, **summ, "exact_cell": bres}
            print(f"[{fam}/{role}] done", flush=True)

    # ---- reference: the single-opponent cohort vs Phase-1 arms facing the same opponent ----
    r = lambda x: x.round(3)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    if args.part in ("main", "all"):
        r(pd.concat(arm_all)).to_csv(OUT / "contrasts_by_arm.csv", index=False)
        r(pd.concat(opp_all)).to_csv(OUT / "contrasts_by_opponent.csv", index=False)
        S = r(pd.DataFrame(sens)); S.to_csv(OUT / "sensitivity.csv", index=False)
        r(pd.DataFrame(cov_rows)).to_csv(OUT / "coverage.csv", index=False)
        json.dump({"per_family_role": inter_all, "B": args.B, "seed": SEED},
                  open(OUT / "interactions.json", "w"), indent=2, default=float)
        print(S.to_string(index=False))
        for k, v in inter_all.items():
            print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()
                      if kk not in ("llm_arm_x_opponent_p_chi2", "exact_cell")})
    c1 = []
    for fam in (FAMS if args.part in ("cohort1", "all") else []):
        Hd, Ld = load(fam, "human_vs_llm"), load(fam, "llm_vs_llm")
        hl = [x for x in set(Hd.f1) | set(Hd.f2) if "human" in x.lower()]
        for role in ROLES:
            H = long_rows(Hd, role, keep_focal=hl[0])
            L = long_rows(Ld, role)
            L = L[L.opp.isin(set(H.opp))]
            if H.empty or L.empty:
                continue
            arm_df, _, _, summ = estimator_a(H, L)
            bres = estimator_b(H, L, args.B, rng)
            fr = arm_df.iloc[-1]
            c1.append({"family": fam, "role": ROLE_NAME[(fam, role)], "opponent": ",".join(sorted(set(H.opp))),
                       "n_human": len(H), "field_delta_pp": fr.delta_pp, "ci_lo": fr.ci_lo, "ci_hi": fr.ci_hi,
                       **{k: summ[k] for k in ["human_rank_of_16_common_weights", "arms_sig_above_human",
                                               "arms_sig_below_human", "arms_indistinguishable"]},
                       "n_llm_arms": len(arm_df) - 1,
                       "exact_cell_delta_pp": bres["exact_cell_delta_vs_field_pp"],
                       "exact_ci_lo": bres["ci_lo"], "exact_ci_hi": bres["ci_hi"],
                       "exact_matched_share": bres["matched_share"]})

    if c1:
        C1 = r(pd.DataFrame(c1)); C1.to_csv(OUT / "cohort1_same_opponent.csv", index=False)
        print(C1.to_string(index=False))


if __name__ == "__main__":
    main()
