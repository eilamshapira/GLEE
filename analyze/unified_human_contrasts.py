"""Unified Human (both cohorts, 5,124 games) identical-opponent contrasts.

2.1  human_same_opponent.py estimator A on the 13 Phase-2 opponents (only multi-opponent-cohort
     human games face them, so unifying the cohorts cannot change these numbers).
2.2  All-14-opponent matched contrast. One joint OLS per family x role:
         y = mu[focal, opponent] + gamma[block, configuration] + e
     block P1 = games vs gemini-1.5-flash (single-opp human cohort + the 13 Phase-1 LLMs
     from llm_vs_llm facing gemini-1.5-flash); block P2 = games vs the 13 Phase-2 arms
     (multi-opp human cohort + the 15 Phase-2 arms from llm_vs_llm_v2). Configuration
     FEs are block-specific, so every opponent-specific contrast is identified within
     its own corpus. Delta_A = mu[Human, A] - mean_{LLM arms facing A} mu[L, A].
     Pooled: sum_A w_A Delta_A with (a) w_A = Human game share, (b) w_A = 1/14.
     SE: cluster-robust by configuration string (configs shared between blocks are one
     cluster). Exact-cell check (estimator B): cells = (block, config, opponent); human
     minus equal-weight LLM-arm mean in the same cell; 95% CI by configuration-cluster
     bootstrap.
2.3  Per-opponent contrasts and Human's rank among agents facing that opponent
     (config-adjusted pair means within the block), all six cells.

Usage: python analyze/unified_human_contrasts.py [--B 2000]
Outputs: output/unified_human/item2/
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analyze"))
import human_same_opponent as hso  # noqa: E402
from human_same_opponent import load, long_rows, ROLE_NAME, FAMS, ROLES, HUMAN  # noqa: E402

OUT = REPO / "output" / "unified_human" / "item2"
SEED = 20261130
Z = stats.norm.ppf(0.975)


def build(fam, role):
    H1 = long_rows(load(fam, "human_vs_llm"), role, keep_focal="human")
    H2 = long_rows(load(fam, "human_vs_llm_v2"), role, keep_focal="human-phase2")
    L1 = long_rows(load(fam, "llm_vs_llm"), role)
    L2 = long_rows(load(fam, "llm_vs_llm_v2"), role)
    L1 = L1[L1.opp.isin(set(H1.opp))]
    L2 = L2[L2.opp.isin(set(H2.opp))]
    assert set(H1.opp) == {"gemini-1.5-flash"}
    for x, b in ((H1, "P1"), (L1, "P1"), (H2, "P2"), (L2, "P2")):
        x["block"] = b
    H = pd.concat([H1, H2], ignore_index=True).assign(focal=HUMAN)
    L = pd.concat([L1, L2], ignore_index=True)
    return H, L, H1, H2, L2


def joint_a(H, L):
    D = pd.concat([H, L], ignore_index=True)[["y", "focal", "opp", "config", "block"]]
    D["pair"] = D.focal + "@" + D.opp
    D["bcfg"] = D.block + "#" + D.config
    # The two blocks share no opponent, so one configuration is dropped in each of them;
    # dropping a single one overall would leave the design rank deficient.
    pairs = pd.get_dummies(D.pair, dtype=float)
    cfgs = pd.get_dummies(D.bcfg, dtype=float).drop(columns=D.groupby("block").bcfg.min())
    X = np.hstack([pairs.to_numpy(), cfgs.to_numpy()])
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1]:
        print(f"[warn] design rank {rank} < {X.shape[1]}")
    m = sm.OLS(D.y.to_numpy(float), X).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(D.config)[0]})
    P, V = m.params, m.cov_params()
    idx = {n: i for i, n in enumerate(pairs.columns)}
    k = len(P)
    opps = sorted(set(H.opp))
    arms_by = {A: sorted(set(L.focal[L.opp == A])) for A in opps}

    def e(f, A):
        v = np.zeros(k); v[idx[f"{f}@{A}"]] = 1; return v

    vecs, rows = {}, []
    for A in opps:
        arms = arms_by[A]
        v = e(HUMAN, A) - np.mean([e(a, A) for a in arms], axis=0)
        vecs[A] = v
        est, se = float(v @ P), float(np.sqrt(v @ V @ v))
        lev = pd.Series({f: float(e(f, A) @ P) for f in arms + [HUMAN]})
        above = sum(float((e(a, A) - e(HUMAN, A)) @ P) - Z * np.sqrt((e(a, A) - e(HUMAN, A)) @ V @ (e(a, A) - e(HUMAN, A))) > 0 for a in arms)
        below = sum(float((e(HUMAN, A) - e(a, A)) @ P) - Z * np.sqrt((e(HUMAN, A) - e(a, A)) @ V @ (e(HUMAN, A) - e(a, A))) > 0 for a in arms)
        rows.append({"opponent": A, "block": H.block[H.opp == A].iloc[0],
                     "human_games": int((H.opp == A).sum()), "n_llm_arms": len(arms),
                     "llm_games": int((L.opp == A).sum()),
                     "delta_vs_field_pp": est, "ci_lo": est - Z * se, "ci_hi": est + Z * se,
                     "human_rank": int(lev.rank(ascending=False)[HUMAN]), "of": len(arms) + 1,
                     "arms_sig_above_human": int(above), "arms_sig_below_human": int(below)})
    opp_df = pd.DataFrame(rows)
    w_h = opp_df.human_games / opp_df.human_games.sum()
    pooled = {}
    for lab, w in (("human_weights", w_h.values), ("equal_weights", np.full(len(opps), 1 / len(opps)))):
        v = sum(wi * vecs[A] for wi, A in zip(w, opp_df.opponent))
        est, se = float(v @ P), float(np.sqrt(v @ V @ v))
        pooled[lab] = (est, est - Z * se, est + Z * se)
    # P1-only / P2-only sub-aggregates (human weights within block), for decomposition
    for b in ("P1", "P2"):
        sub = opp_df[opp_df.block == b]
        w = sub.human_games / sub.human_games.sum()
        v = sum(wi * vecs[A] for wi, A in zip(w, sub.opponent))
        est, se = float(v @ P), float(np.sqrt(v @ V @ v))
        pooled[f"{b}_only"] = (est, est - Z * se, est + Z * se)
    # Wald: Human-vs-field contrast equal across all 14 opponents
    C = np.array([vecs[A] for A in opps]); C = C[1:] - C[:-1]
    d = C @ P; stat = float(d @ np.linalg.pinv(C @ V @ C.T) @ d)
    wald = {"chi2": stat, "df": len(d), "p": float(stats.chi2.sf(stat, len(d)))}
    return opp_df, pooled, wald, int(D.config.nunique())


def exact_b(H, L, B, rng):
    h = H.groupby(["block", "config", "opp"]).y.agg(nH="size", yH="mean").reset_index()
    l = (L.groupby(["block", "config", "opp", "focal"]).y.mean().reset_index()
           .groupby(["block", "config", "opp"]).y.mean().rename("yF").reset_index())
    m = h.merge(l, on=["block", "config", "opp"], how="left")
    m = m[m.yF.notna()].reset_index(drop=True)
    cfgs = sorted(set(m.config)); ci = m.config.map({c: i for i, c in enumerate(cfgs)}).values
    opps = sorted(set(H.opp)); oi = m.opp.map({o: i for i, o in enumerate(opps)}).values
    nC, nO = len(cfgs), len(opps)
    a = np.zeros((nC, nO)); b = np.zeros((nC, nO))
    np.add.at(a, (ci, oi), (m.nH * (m.yH - m.yF)).values)
    np.add.at(b, (ci, oi), m.nH.values)
    W = rng.multinomial(nC, np.full(nC, 1 / nC), size=B).astype(float)

    def stat(Wa, Wb):  # Wa,Wb: (..., nO)
        hw = Wa.sum(-1) / Wb.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            eq = np.nanmean(Wa / Wb, axis=-1)
        return hw, eq
    hw0, eq0 = stat(a.sum(0), b.sum(0))
    hwB, eqB = stat(W @ a, W @ b)
    return {"human_weights": (hw0, *np.nanpercentile(hwB, [2.5, 97.5])),
            "equal_weights": (eq0, *np.nanpercentile(eqB, [2.5, 97.5])),
            "matched_share": b.sum() / len(H)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args(); rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    r21, r22, r23, walds = [], [], [], {}
    for fam in FAMS:
        for role in ROLES:
            H, L, H1, H2, L2 = build(fam, role)
            rn = ROLE_NAME[(fam, role)]
            # 2.1: estimator A on Phase-2 opponents (only H2 faces them)
            arm_df, opp21, inter, summ = hso.estimator_a(H2, L2)
            f = arm_df.iloc[-1]
            r21.append({"family": fam, "role": rn, "n_human": len(H2), "delta_pp": f.delta_pp,
                        "ci_lo": f.ci_lo, "ci_hi": f.ci_hi,
                        "human_rank_of_16": summ["human_rank_of_16_common_weights"],
                        "arms_sig_above_human": summ["arms_sig_above_human"],
                        "arms_sig_below_human": summ["arms_sig_below_human"],
                        "human_x_opp_p": inter["p_chi2"]})
            # 2.2 / 2.3
            opp_df, pooled, wald, ncfg = joint_a(H, L)
            bres = exact_b(H, L, args.B, rng)
            row = {"family": fam, "role": rn, "n_human_total": len(H), "n_human_P1": len(H1),
                   "n_human_P2": len(H2), "n_llm_games": len(L), "n_configs": ncfg,
                   "exact_matched_share": bres["matched_share"],
                   "human_x_opp_wald_p": wald["p"], "wald_df": wald["df"]}
            for lab, (e, lo, hi) in pooled.items():
                row.update({f"A_{lab}": e, f"A_{lab}_lo": lo, f"A_{lab}_hi": hi})
            for lab in ("human_weights", "equal_weights"):
                e, lo, hi = bres[lab]
                row.update({f"B_{lab}": e, f"B_{lab}_lo": lo, f"B_{lab}_hi": hi})
            r22.append(row)
            opp_df.insert(0, "role", rn); opp_df.insert(0, "family", fam)
            r23.append(opp_df)
            walds[f"{fam}/{rn}"] = wald
            print(f"[{fam}/{rn}] done", flush=True)
    R = lambda x: x.round(3)
    R(pd.DataFrame(r21)).to_csv(OUT / "item2_1_phase2_identical_opponent.csv", index=False)
    R(pd.DataFrame(r22)).to_csv(OUT / "item2_2_all14_matched.csv", index=False)
    R(pd.concat(r23)).to_csv(OUT / "item2_3_per_opponent.csv", index=False)
    json.dump({"wald": walds, "B": args.B, "seed": SEED}, open(OUT / "meta.json", "w"), indent=2)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    for x in (pd.DataFrame(r21), pd.DataFrame(r22), pd.concat(r23)):
        print(R(x).to_string(index=False))


if __name__ == "__main__":
    main()
