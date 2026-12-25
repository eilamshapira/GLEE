"""
Per-coefficient confidence intervals and pairwise parameter interactions.

Every coefficient gets its own 95% CI and p-value, and a second model adds all
pairwise game-parameter interactions to test whether they matter.

For each family x metric (x myopic split for persuasion) we fit two OLS models on
the same one-hot design used for Table 5 (baselines from ML.py:431):
  A) main effects only  — the current paper model.
  B) main effects + pairwise game-parameter interactions.
and report:
  * a per-coefficient table (coef, SE, 95% CI, p-value, significance);
  * the interaction coefficients + a joint cluster-robust Wald test that all
    interaction coefficients are zero;
  * adj-R2 / AIC / BIC for A vs B — robustness of the additive model.

STANDARD ERRORS ARE CONFIG-CLUSTERED. Games are not
independent draws: every game belongs to a configuration cell (a unique
combination of the game-parameter columns), and outcomes are correlated within a
cell. All reported SEs / 95% CIs / p-values therefore use cluster-robust (CRVE)
covariance with clusters = the concatenation of the game-parameter columns —
the same scheme as analyze/unified_paper_tables.py. Plain-OLS (iid) SEs are
anti-conservative here and are NOT reported. The joint interaction test is a
Wald test on the interaction coefficients under the same clustered covariance
(the previous anova_lm F-test assumed iid errors); if the robust test is
infeasible for a slice (rank-deficient constraint covariance), the summary says
so explicitly in `interaction_test` instead of silently falling back to iid.

Outputs (gitignored under output/): per-family/metric coefficient CSVs, an
interactions CSV, a model-comparison summary CSV, LaTeX for the paper, and a
README with the headline numbers.

Usage:
    python analyze/interactions_ci.py                       # llm_vs_llm, all families
    python analyze/interactions_ci.py --families bargaining --dataset llm_vs_llm
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from metrics import BargainingMetrics, NegotiationMetrics, PersuasionMetrics  # noqa: E402

warnings.simplefilter("ignore")  # statsmodels chatter on rank-deficient corners

METRICS = ["fairness", "efficiency", "alice_self_gain", "bob_self_gain"]

# Game parameters per family (source of truth: ML.py:318 params_per_familiy).
PARAMS_PER_FAMILY = {
    "persuasion": ["game_args_is_myopic", "game_args_product_price", "game_args_p",
                   "game_args_v", "game_args_is_seller_know_cv", "game_args_is_buyer_know_p",
                   "game_args_seller_message_type", "game_args_allow_buyer_message"],
    "negotiation": ["game_args_complete_information", "game_args_messages_allowed",
                    "game_args_max_rounds", "game_args_seller_value", "game_args_buyer_value",
                    "game_args_product_price_order"],
    "bargaining": ["game_args_complete_information", "game_args_messages_allowed",
                   "game_args_max_rounds", "game_args_delta_1", "game_args_delta_2",
                   "game_args_money_to_divide"],
}
MODEL_COLS = ["player_1_args_model_name", "player_2_args_model_name"]

# Reference levels for the one-hot baselines (source of truth: ML.py:431).
FORCED_BASELINES = {
    "persuasion": {"game_args_is_myopic": "False", "game_args_product_price": "10000.0",
                   "game_args_p": "0.5", "game_args_v": "1.25", "game_args_is_seller_know_cv": "True",
                   "game_args_seller_message_type": "binary",
                   "player_1_args_model_name": "gemini-1.5-flash",
                   "player_2_args_model_name": "gemini-1.5-flash"},
    "negotiation": {"game_args_complete_information": "True", "game_args_messages_allowed": "False",
                    "game_args_max_rounds": "1.0", "game_args_seller_value": "1.0",
                    "game_args_buyer_value": "1.0", "game_args_product_price_order": "10000.0",
                    "player_1_args_model_name": "gemini-1.5-flash",
                    "player_2_args_model_name": "gemini-1.5-flash"},
    "bargaining": {"game_args_complete_information": "True", "game_args_messages_allowed": "False",
                   "game_args_max_rounds": "inf", "game_args_delta_1": "0.9", "game_args_delta_2": "0.9",
                   "game_args_money_to_divide": "10000.0",
                   "player_1_args_model_name": "gemini-1.5-flash",
                   "player_2_args_model_name": "gemini-1.5-flash"},
}

METRIC_CLASS = {"bargaining": BargainingMetrics, "negotiation": NegotiationMetrics,
                "persuasion": PersuasionMetrics}


def fix_infinity(family, X):
    """Collapse any horizon > 20 rounds to 'inf' (source: ML.py:412)."""
    if family == "persuasion":
        return X
    col = "game_args_max_rounds"

    def norm(v):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return "inf" if v > 20 else f"{float(v):.1f}"
        return v
    X = X.copy()
    X[col] = X[col].apply(norm)
    return X


# litellm provider prefixes; the SAME model can appear both bare and prefixed
# (e.g. 'gemini-1.5-flash' vs 'vertex_ai/gemini-1.5-flash', 'grok-2-1212' vs
# 'xai/grok-2-1212'). Strip the leading provider segment uniformly so every model
# collapses to one canonical short name (13, not 23). Note: only a known provider
# prefix is removed, so 'meta/llama-3.3-70b...' keeps its 'meta/' org segment while
# 'vertex_ai/meta/llama-3.3-70b...' -> 'meta/llama-3.3-70b...' merges into it.
PROVIDER_PREFIXES = ("vertex_ai/", "xai/", "openai/", "anthropic/", "google/", "mistral/")


def canonical_model(name):
    if not isinstance(name, str):
        return name
    for p in PROVIDER_PREFIXES:
        if name.startswith(p):
            return name[len(p):]
    return name


def load_family(family, path):
    """Return the per-game dataframe with computed metrics (mirrors ML.load_data)."""
    m = METRIC_CLASS[family](path, drop_unknown_llms=False)
    data = m.data.copy()
    data["fairness"] = data["fairness"].clip(0, 1)
    data["efficiency"] = data["efficiency"].clip(0, 1)
    for pid in (1, 2):
        col = f"player_{pid}_args_model_name"
        data[col] = data[col].map(canonical_model)
    # Keep a game whenever at least one metric is defined. Persuasion efficiency
    # (k/n) is undefined when no round had a high-quality product and fairness
    # (r/(T-n)) when no round had a low-quality one; such games still count for
    # the metrics they do define. Every consumer drops NaN for its own metric.
    data = data.dropna(subset=METRICS, how="all")
    return fix_infinity(family, data)


def resolve_baseline(desired, levels):
    """Map a desired baseline string to the actual level present in the data.
    Matches exactly, else by numeric value ('10000.0' -> '10000'), else falls
    back to the first sorted level."""
    if desired is None:
        return sorted(levels)[0]
    if desired in levels:
        return desired
    try:
        d = float(desired)
        for lv in levels:
            try:
                if float(lv) == d:
                    return lv
            except ValueError:
                continue
    except ValueError:
        pass
    # model names may carry a provider prefix ('vertex_ai/gemini-1.5-flash')
    for lv in levels:
        if str(lv).split("/")[-1] == desired:
            return lv
    fallback = sorted(levels)[0]
    print(f"[warn] baseline {desired!r} not in {sorted(levels)[:6]}...; using {fallback!r}")
    return fallback


def _term(col, baselines):
    """patsy term with an explicit Treatment reference when we have one."""
    ref = baselines.get(col)
    return f"C({col}, Treatment(reference={ref!r}))" if ref is not None else f"C({col})"


def _pretty(term):
    """Strip the C(..., Treatment(...)) wrapper for readable output."""
    import re
    term = re.sub(r"C\(([^,]+), Treatment\(reference=[^)]*\)\)", r"\1", term)
    return term.replace("[T.", "=").replace("]", "")


def fit_pair(data, family, metric):
    """Fit main-effects (A) and +interactions (B) models with config-clustered
    (CRVE) covariance; return (A, B, feature_cols, model_cols, n_clusters)."""
    feats = [c for c in PARAMS_PER_FAMILY[family] if c in data.columns]
    cols = feats + [c for c in MODEL_COLS if c in data.columns]
    d = data[cols + [metric]].dropna(subset=[metric]).copy()
    for c in cols:
        d[c] = d[c].astype(str)
    # cluster = the configuration cell: concatenation of ALL game-parameter
    # columns (same pattern as unified_paper_tables.py). Games within a cell
    # share every game parameter and are correlated; iid SEs would be
    # anti-conservative.
    d["_cluster"] = d[feats].agg("|".join, axis=1)
    # drop parameters that are constant in this slice (nothing to estimate)
    feats = [c for c in feats if d[c].nunique() > 1]
    model_cols = [c for c in MODEL_COLS if c in d.columns and d[c].nunique() > 1]
    bl = {c: resolve_baseline(FORCED_BASELINES[family].get(c), d[c].unique())
          for c in feats + model_cols}

    main_terms = [_term(c, bl) for c in feats + model_cols]
    main_formula = f"Q('{metric}') ~ " + " + ".join(main_terms)
    # pairwise interactions among GAME parameters only (that is what "each
    # parameter contributes independently" refers to in Table 5).
    inter_terms = [f"{_term(feats[i], bl)}:{_term(feats[j], bl)}"
                   for i in range(len(feats)) for j in range(i + 1, len(feats))]
    inter_formula = main_formula + (" + " + " + ".join(inter_terms) if inter_terms else "")

    cluster_kw = dict(cov_type="cluster", cov_kwds={"groups": d["_cluster"]})
    A = smf.ols(main_formula, data=d).fit(**cluster_kw)
    B = smf.ols(inter_formula, data=d).fit(**cluster_kw)
    return A, B, feats, model_cols, int(d["_cluster"].nunique())


def robust_interaction_wald(B):
    """Cluster-robust joint Wald test that ALL interaction coefficients are zero.

    Uses B's (clustered) covariance, so this replaces the iid anova_lm F-test.
    Returns (F, p, note). If the test is infeasible on the robust covariance
    (rank-deficient constraint covariance — e.g. sparse cells or too few
    clusters), returns (nan, nan, explicit reason) — never a silent iid fallback.
    """
    names = [n for n in B.params.index if ":" in n]
    if not names:
        return np.nan, np.nan, "no interaction terms"
    R = np.zeros((len(names), len(B.params)))
    for i, n in enumerate(names):
        R[i, B.params.index.get_loc(n)] = 1.0
    try:
        vcv = R @ np.asarray(B.cov_params()) @ R.T
        rank = int(np.linalg.matrix_rank(vcv))
        if rank < len(names):
            return np.nan, np.nan, (f"infeasible: robust covariance of the {len(names)} "
                                    f"interaction constraints has rank {rank}")
        wt = B.wald_test(R, use_f=True, scalar=True)
        return float(wt.statistic), float(wt.pvalue), "cluster-robust Wald (F)"
    except Exception as e:  # explicit, per audit M2: no silent fallback
        return np.nan, np.nan, f"infeasible: {type(e).__name__}: {e}"


def coef_table(res, kind):
    """coef / SE / 95% CI / p-value / stars for every term of a fitted model.
    With the clustered fit, se / ci / pval are all cluster-robust."""
    ci = res.conf_int()
    ci.columns = ["ci_low", "ci_high"]
    out = pd.DataFrame({"coef": res.params, "se": res.bse, "pval": res.pvalues})
    out = out.join(ci)
    out.insert(0, "term", [_pretty(t) for t in out.index])
    out["is_interaction"] = [":" in t for t in out.index]
    out["kind"] = kind
    def stars(p):
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    out["sig"] = out["pval"].apply(stars)
    return out.reset_index(drop=True)


def run(args):
    out_dir = args.out
    os.makedirs(os.path.join(out_dir, "coefs"), exist_ok=True)
    summary_rows, interaction_rows = [], []

    for family in args.families:
        path = os.path.join(args.input_dir, f"{args.dataset}_{family}_with_stats.csv")
        if not os.path.exists(path):
            print(f"[skip] {family}: {path} not found")
            continue
        data = load_family(family, path)
        splits = ([("myopic", data[data["game_args_is_myopic"] == True]),
                   ("non_myopic", data[data["game_args_is_myopic"] == False])]
                  if family == "persuasion" else [("all", data)])

        for split_name, sd in splits:
            if len(sd) < 50:
                print(f"[skip] {family}/{split_name}: only {len(sd)} rows")
                continue
            for metric in METRICS:
                A, B, feats, model_cols, n_clusters = fit_pair(sd, family, metric)
                # per-coefficient tables (A = the fixed Table-5 model);
                # se / ci / pval are config-cluster robust.
                ca = coef_table(A, "main")
                cb = coef_table(B, "interaction")
                tag = f"{args.dataset}_{family}_{split_name}_{metric}"
                ca.to_csv(os.path.join(out_dir, "coefs", f"{tag}_main.csv"), index=False)
                cb[cb["is_interaction"]].to_csv(
                    os.path.join(out_dir, "coefs", f"{tag}_interactions.csv"), index=False)

                # joint test: do the interaction terms add anything?
                # (cluster-robust Wald on B's interaction coefficients)
                f_stat, f_p, test_note = robust_interaction_wald(B)
                if test_note.startswith("infeasible"):
                    print(f"[warn] robust Wald {tag}: {test_note}")

                inter = cb[cb["is_interaction"]]
                n_sig_inter = int((inter["pval"] < 0.05).sum())
                ci_a = A.conf_int()
                summary_rows.append({
                    "family": family, "split": split_name, "metric": metric,
                    "n_obs": int(A.nobs), "n_clusters": n_clusters, "n_params": len(feats),
                    "adj_r2_main": A.rsquared_adj, "adj_r2_inter": B.rsquared_adj,
                    "delta_adj_r2": B.rsquared_adj - A.rsquared_adj,
                    "aic_main": A.aic, "aic_inter": B.aic,
                    "bic_main": A.bic, "bic_inter": B.bic,
                    "interaction_F": f_stat, "interaction_p": f_p,
                    "interaction_test": test_note,
                    "n_interaction_terms": int(inter.shape[0]), "n_sig_interactions": n_sig_inter,
                    "main_ci_halfwidth_median": float(((ci_a[1] - ci_a[0]) / 2).median()),
                })
                # keep the significant interactions for a combined report
                sig = inter[inter["pval"] < 0.05].copy()
                sig.insert(0, "family", family); sig.insert(1, "split", split_name)
                sig.insert(2, "metric", metric)
                interaction_rows.append(sig)
                print(f"[ok] {tag}: adjR2 {A.rsquared_adj:.3f}->{B.rsquared_adj:.3f} "
                      f"| robust Wald F={f_stat:.2f} p={f_p:.1e} ({n_clusters} clusters) "
                      f"| {n_sig_inter}/{inter.shape[0]} sig")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(out_dir, "model_comparison_summary.csv"), index=False)
    if interaction_rows:
        pd.concat(interaction_rows, ignore_index=True).to_csv(
            os.path.join(out_dir, "significant_interactions.csv"), index=False)
    write_latex_and_readme(summary, out_dir, args)
    print(f"\nDone. Outputs in {out_dir}/")
    return summary


def write_latex_and_readme(summary, out_dir, args):
    if summary.empty:
        return
    # model-comparison LaTeX
    tex = summary.copy()
    tex["Adj. $R^2$ (main / +int.)"] = tex.apply(
        lambda r: f"{r.adj_r2_main:.3f} / {r.adj_r2_inter:.3f}", axis=1)
    tex["Interaction $F$ ($p$)"] = tex.apply(
        lambda r: (f"{r.interaction_F:.1f} ({r.interaction_p:.1e})"
                   if np.isfinite(r.interaction_F) else "infeasible"), axis=1)
    tex["Sig. int."] = tex.apply(lambda r: f"{r.n_sig_interactions}/{r.n_interaction_terms}", axis=1)
    cols = {"family": "Family", "split": "Split", "metric": "Metric",
            "Adj. $R^2$ (main / +int.)": "Adj. $R^2$ (main / +int.)",
            "Interaction $F$ ($p$)": "Interaction $F$ ($p$)", "Sig. int.": "Sig. int."}
    tex = tex[list(cols)].rename(columns=cols)
    with open(os.path.join(out_dir, "model_comparison.tex"), "w") as f:
        f.write(tex.to_latex(index=False, escape=False,
                             caption="Main-effects vs.\\ interaction OLS per family/metric: "
                                     "adjusted $R^2$, joint cluster-robust Wald test that "
                                     "pairwise parameter interactions are zero, and count of "
                                     "significant interactions. Standard errors are clustered "
                                     "by game-parameter configuration cell.",
                             label="tab:interactions"))

    n = len(summary)
    n_sig = int((summary["interaction_p"] < 0.05).sum())
    n_infeasible = int(summary["interaction_F"].isna().sum())
    med_gain = summary["delta_adj_r2"].median()
    infeasible_note = (f" ({n_infeasible} slice(s) infeasible on the robust "
                       f"covariance — see `interaction_test`)" if n_infeasible else "")
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write(f"""# Interactions and per-coefficient CIs

Reproduce: `python analyze/interactions_ci.py --dataset {args.dataset}`

**All SEs / 95% CIs / p-values are cluster-robust (CRVE), clustered by
game-parameter configuration cell**(same scheme as
`analyze/unified_paper_tables.py`) — games within a configuration are correlated,
so iid OLS SEs would be anti-conservative.

1. **Per-coefficient CIs & significance** (not one `±` per sub-table):
   `coefs/<dataset>_<family>_<split>_<metric>_main.csv` has, for every coefficient,
   `coef, se, ci_low, ci_high, pval, sig` (95% config-clustered CIs, stars).
2. **Interaction terms** (tests "each parameter contributes independently"):
   `coefs/..._interactions.csv` per slice; `significant_interactions.csv` combined.
   In **{n_sig}/{n}** family×metric slices the pairwise interactions are jointly
   significant (cluster-robust Wald test, p<0.05){infeasible_note} — see
   `model_comparison_summary.csv`.
3. **Robustness of the additive model**: median adj-$R^2$ gain from adding all
   pairwise interactions is **{med_gain:+.4f}**; AIC/BIC per slice in the summary.
   `model_comparison.tex` is the paper-ready table.

Interpretation: the additive Table-5 model is a reasonable
first-order summary (small adj-$R^2$ gain), but interactions are statistically
detectable.
""")


def main():
    ap = argparse.ArgumentParser(description="interactions + per-coefficient CIs")
    ap.add_argument("--families", nargs="+", default=["bargaining", "negotiation", "persuasion"])
    ap.add_argument("--dataset", default="llm_vs_llm", help="llm_vs_llm or human_vs_llm")
    ap.add_argument("--input-dir", default="output/configs", dest="input_dir")
    ap.add_argument("--out", default="output/interactions_ci")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
