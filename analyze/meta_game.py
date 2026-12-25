"""The meta-game over agent choice: payoff bimatrices, pure Nash equilibria, fragility.

* **Payoffs are parameter-controlled, not raw averages.** For each family and role
  we fit self-gain on ordered-pair fixed effects plus the full game
  parameterization, with configuration-clustered standard errors, and read the
  payoff of the ordered pair (i, j) off the pair coefficient. Averaging over
  heterogeneous configurations is therefore replaced by adjusting for them.
* **Density is reported per cell**.
* **Fragility is measured, not asserted**: for every equilibrium we report each
  principal's best-response margin (how much the best unilateral deviation would
  gain, which is negative at an equilibrium) both in points of self-gain and in
  standard errors of the underlying payoff difference, plus the share of
  configuration-level bootstrap resamples in which the profile stays an
  equilibrium.
* **Model-set dependence is made explicit** by solving the meta-game separately on
  each strategy space: the 13 Phase-1 models, the 15 Phase-2 arms, and the 4
  anchors present in both.

Usage (from the repo root):
    python analyze/meta_game.py                 # all families, all strategy spaces
    python analyze/meta_game.py --bootstrap 0   # skip the fragility bootstrap

Outputs (output/meta_game/):
    payoffs_<space>_<family>.csv     ordered-pair payoffs (both roles) + n
    equilibria.csv                   every pure-strategy NE with margins + survival
    README.md                        printed summary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analyze"))
from interactions_ci import PARAMS_PER_FAMILY, load_family  # noqa: E402
from pair_heatmaps import ALIASES, ANCHORS, DISPLAY, P1_ONLY, P2_ONLY  # noqa: E402

FAMILIES = ["bargaining", "negotiation", "persuasion"]
SPACES = {
    "phase1": P1_ONLY + ANCHORS,   # the 13 models of the published analysis
    "phase2": ANCHORS + P2_ONLY,   # the 15 arms of the reasoning phase
    "anchors": ANCHORS,            # the 4 agents present in both
}
P1_COL, P2_COL = "player_1_args_model_name", "player_2_args_model_name"


def load_pooled(family):
    """Both collection phases on one axis, with the pair-naming aliases applied."""
    frames = []
    for path in [f"output/configs/llm_vs_llm_{family}_with_stats.csv",
                 f"output/configs/llm_vs_llm_v2_{family}_with_stats.csv"]:
        frames.append(load_family(family, path))
    d = pd.concat(frames, ignore_index=True)
    for col in (P1_COL, P2_COL):
        d[col] = d[col].replace(ALIASES)
    return d


def payoff_matrices(family, d, agents):
    """Parameter-controlled payoff bimatrices over `agents`.

    Returns (A, B, N, SE_A, SE_B): Alice's payoff, Bob's payoff, the number of
    games behind each cell, and the standard errors of the two payoff estimates,
    all indexed [alice_agent, bob_agent] and expressed in points of self-gain.
    """
    d = d[d[P1_COL].isin(agents) & d[P2_COL].isin(agents)].copy()
    d["pair"] = d[P1_COL] + "|" + d[P2_COL]
    feats = [c for c in PARAMS_PER_FAMILY[family] if c in d.columns]
    for c in feats:
        d[c] = d[c].astype(str)
    d["cluster"] = d[feats].agg("|".join, axis=1)
    idx = pd.Index(agents, name="alice")
    cols = pd.Index(agents, name="bob")
    out = {}
    for role, metric in (("alice", "alice_self_gain"), ("bob", "bob_self_gain")):
        dd = d.dropna(subset=[metric])
        ref = dd["pair"].value_counts().idxmax()  # densest cell as the reference
        terms = " + ".join([f"C(pair, Treatment('{ref}'))"] +
                           [f"C(Q('{c}'))" for c in feats if dd[c].nunique() > 1])
        m = smf.ols(f"Q('{metric}') ~ {terms}", data=dd).fit(
            cov_type="cluster", cov_kwds={"groups": dd["cluster"]})
        pre = f"C(pair, Treatment('{ref}'))[T."
        coef = {ref: 0.0}
        se = {ref: 0.0}
        for name, value in m.params.items():
            if name.startswith(pre):
                coef[name[len(pre):-1]] = value * 100
                se[name[len(pre):-1]] = m.bse[name] * 100
        mat = pd.DataFrame(np.nan, index=idx, columns=cols)
        mat_se = pd.DataFrame(np.nan, index=idx, columns=cols)
        for pair, value in coef.items():
            a, b = pair.split("|")
            if a in mat.index and b in mat.columns:
                mat.loc[a, b] = value
                mat_se.loc[a, b] = se[pair]
        out[role] = (mat, mat_se)
    n = (d.groupby([P1_COL, P2_COL]).size().unstack()
         .reindex(index=idx, columns=cols))
    return out["alice"][0], out["bob"][0], n, out["alice"][1], out["bob"][1]


def pure_equilibria(A, B):
    """Ordered pairs (i, j) where neither principal gains by switching agent."""
    eq = []
    for i in A.index:
        for j in A.columns:
            if pd.isna(A.loc[i, j]) or pd.isna(B.loc[i, j]):
                continue
            col_a = A[j].dropna()          # Alice deviates, Bob's agent fixed
            row_b = B.loc[i].dropna()      # Bob deviates, Alice's agent fixed
            if A.loc[i, j] >= col_a.max() - 1e-12 and B.loc[i, j] >= row_b.max() - 1e-12:
                eq.append((i, j))
    return eq


def margins(A, B, SE_A, SE_B, i, j):
    """Best-response margins: how much the best unilateral deviation would gain.

    Negative means the profile is strictly stable; the value is also expressed in
    standard errors of the payoff difference, which is what "fragile" should mean.
    """
    out = {}
    # Alice deviates along column j (Bob's agent fixed); Bob deviates along row i.
    for role, M, SE, axis, own in (("alice", A, SE_A, "col", i), ("bob", B, SE_B, "row", j)):
        series = M[j] if axis == "col" else M.loc[i]
        se_series = SE[j] if axis == "col" else SE.loc[i]
        alt = series.drop(index=own).dropna()
        if alt.empty:
            out[f"{role}_margin"] = np.nan
            out[f"{role}_margin_se_units"] = np.nan
            out[f"{role}_runner_up"] = ""
            continue
        best = alt.idxmax()
        gap = alt[best] - series[own]  # <= 0 at an equilibrium
        se = float(np.sqrt(se_series[own] ** 2 + se_series[best] ** 2))
        out[f"{role}_margin"] = gap
        out[f"{role}_margin_se_units"] = gap / se if se > 0 else np.nan
        out[f"{role}_runner_up"] = best
    return out


def bootstrap_survival(family, d, agents, eqs, n_boot, rng):
    """Share of configuration-level resamples in which each profile stays an NE.

    Configurations, not games, are resampled: the
    equilibria are averages over heterogeneous configurations, so the relevant
    sampling unit is the configuration cell. Within a resample the payoff is the
    configuration-weighted mean, which is the fast analogue of the regression.
    """
    if not eqs or n_boot <= 0:
        return {e: np.nan for e in eqs}
    d = d[d[P1_COL].isin(agents) & d[P2_COL].isin(agents)].copy()
    feats = [c for c in PARAMS_PER_FAMILY[family] if c in d.columns]
    for c in feats:
        d[c] = d[c].astype(str)
    d["cfg"] = d[feats].agg("|".join, axis=1)
    cell = (d.groupby([P1_COL, P2_COL, "cfg"])[["alice_self_gain", "bob_self_gain"]]
            .mean().reset_index())
    configs = cell["cfg"].unique()
    hits = {e: 0 for e in eqs}
    for _ in range(n_boot):
        keep = rng.choice(configs, size=len(configs), replace=True)
        sub = cell[cell["cfg"].isin(set(keep))]
        A = sub.groupby([P1_COL, P2_COL])["alice_self_gain"].mean().unstack()
        B = sub.groupby([P1_COL, P2_COL])["bob_self_gain"].mean().unstack()
        A = A.reindex(index=agents, columns=agents)
        B = B.reindex(index=agents, columns=agents)
        for (i, j) in eqs:
            if pd.isna(A.loc[i, j]) or pd.isna(B.loc[i, j]):
                continue
            if (A.loc[i, j] >= A[j].dropna().max() - 1e-12 and
                    B.loc[i, j] >= B.loc[i].dropna().max() - 1e-12):
                hits[(i, j)] += 1
    return {e: hits[e] / n_boot for e in eqs}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=200,
                    help="configuration-level resamples for the fragility check (0 to skip)")
    ap.add_argument("--seed", type=int, default=20260813)
    args = ap.parse_args()

    out_dir = REPO_ROOT / "output" / "meta_game"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows, lines = [], []

    for family in FAMILIES:
        d = load_pooled(family)
        for space, agents in SPACES.items():
            A, B, N, SE_A, SE_B = payoff_matrices(family, d, agents)
            pd.concat({"alice_payoff": A, "bob_payoff": B, "n_games": N},
                      axis=0).to_csv(out_dir / f"payoffs_{space}_{family}.csv")
            eqs = pure_equilibria(A, B)
            surv = bootstrap_survival(family, d, agents, eqs, args.bootstrap, rng)
            dens = N.stack()
            head = (f"{family} / {space}: {len(agents)} agents, "
                    f"{int(dens.notna().sum())} populated cells "
                    f"(min {int(dens.min())} games), {len(eqs)} pure NE")
            print(head)
            lines.append(head)
            for (i, j) in eqs:
                rec = dict(family=family, space=space, alice_agent=i, bob_agent=j,
                           alice_payoff=A.loc[i, j], bob_payoff=B.loc[i, j],
                           n_games=int(N.loc[i, j]), survival=surv[(i, j)])
                rec.update(margins(A, B, SE_A, SE_B, i, j))
                rows.append(rec)
                line = (f"    ({DISPLAY.get(i, i)}, {DISPLAY.get(j, j)}): "
                        f"margins alice {rec['alice_margin']:+.2f}pp "
                        f"({rec['alice_margin_se_units']:+.1f} SE), "
                        f"bob {rec['bob_margin']:+.2f}pp "
                        f"({rec['bob_margin_se_units']:+.1f} SE), "
                        f"survival {surv[(i, j)]:.2f}")
                print(line)
                lines.append(line)

    eq_df = pd.DataFrame(rows)
    eq_df.to_csv(out_dir / "equilibria.csv", index=False)
    (out_dir / "README.md").write_text(
        "# Meta-game over agent choice\n\n"
        "Payoffs are ordered-pair fixed effects from a per-family, per-role regression of\n"
        "self-gain on the pair and the full game parameterization, with configuration-clustered\n"
        "standard errors (points of self-gain). Margins are best-response gaps at the\n"
        "equilibrium (negative = strictly stable), also in standard errors of the payoff\n"
        "difference. Survival is the share of configuration-level bootstrap resamples in which\n"
        "the profile remains an equilibrium.\n\n```\n" + "\n".join(lines) + "\n```\n")
    print(f"\nwrote {out_dir}/equilibria.csv and payoff matrices")


if __name__ == "__main__":
    main()
