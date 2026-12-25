"""
Robustness of the parameter effects and the model ranking to configuration subsampling.

We resample CONFIGURATIONS (unique game-parameter combos) and recompute the two
kinds of relative comparison the paper reports:

  Table 6 (model comparison): rank the models by mean self-gain. For each of B
  subsamples (a fraction of configurations, without replacement) we recompute the
  ranking and measure Spearman rho / Kendall tau against the full-data ranking, plus
  each model's rank spread. High correlation + small rank movement => robust.

  Table 5 (parameter effects): refit the main-effects one-hot OLS (same design and
  baselines as interactions_ci.py / ML.py) per metric on each subsample and record the SIGN of every
  game-parameter coefficient. We report, per coefficient, the fraction of subsamples
  whose sign matches the full-data sign (sign stability), and summarize how many
  coefficients are >=95% sign-stable.

Reuses analyze/interactions_ci.py (load + baselines + params). Outputs (gitignored
under output/): ranking-stability CSVs, coefficient sign-stability CSVs, README.

Usage:
    python analyze/subsampling_robustness.py                        # llm_vs_llm, all families
    python analyze/subsampling_robustness.py --B 200 --frac 0.5
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, kendalltau

sys.path.append(os.path.dirname(__file__))
from interactions_ci import (load_family, PARAMS_PER_FAMILY, FORCED_BASELINES,
                             resolve_baseline, _term, METRICS)


def config_key(df, cfg_cols):
    return df[cfg_cols].astype(str).agg("|".join, axis=1)


def model_self_gain_long(df):
    """Long table: one row per (game, player) with that player's model and self-gain."""
    a = pd.DataFrame({"model": df["player_1_args_model_name"], "self_gain": df["alice_self_gain"],
                      "cfg": df["_cfg"]})
    b = pd.DataFrame({"model": df["player_2_args_model_name"], "self_gain": df["bob_self_gain"],
                      "cfg": df["_cfg"]})
    return pd.concat([a, b], ignore_index=True)


def ranking_from_long(long_df, configs=None):
    d = long_df if configs is None else long_df[long_df["cfg"].isin(configs)]
    means = d.groupby("model")["self_gain"].mean()
    return means.sort_values(ascending=False)


def rank_stability(df, family, cfg_cols, B, frac, rng):
    long_df = model_self_gain_long(df)
    full = ranking_from_long(long_df)
    models = list(full.index)
    full_rank = {m: i for i, m in enumerate(full.index)}
    configs = df["_cfg"].unique()
    k = max(1, int(round(len(configs) * frac)))

    spear, kend, rank_records = [], [], {m: [] for m in models}
    for _ in range(B):
        sub = rng.choice(configs, size=k, replace=False)
        r = ranking_from_long(long_df, set(sub))
        r = r.reindex(models)  # keep all models comparable
        # order both the same way for correlation
        sub_rank = r.rank(ascending=False)
        full_vals = full.reindex(models).values
        sub_vals = r.values
        mask = ~np.isnan(sub_vals)
        if mask.sum() >= 3:
            spear.append(spearmanr(full_vals[mask], sub_vals[mask]).correlation)
            kend.append(kendalltau(full_vals[mask], sub_vals[mask]).correlation)
        for m in models:
            rank_records[m].append(sub_rank.get(m, np.nan))

    stab = {
        "family": family, "n_models": len(models), "B": B, "frac": frac,
        "mean_spearman": float(np.nanmean(spear)), "p05_spearman": float(np.nanpercentile(spear, 5)),
        "mean_kendall": float(np.nanmean(kend)), "p05_kendall": float(np.nanpercentile(kend, 5)),
    }
    rank_dist = pd.DataFrame([
        {"family": family, "model": m, "full_rank": full_rank[m] + 1,
         "mean_rank": float(np.nanmean(rank_records[m])),
         "min_rank": float(np.nanmin(rank_records[m])), "max_rank": float(np.nanmax(rank_records[m]))}
        for m in models])
    stab["max_rank_change"] = float((rank_dist["max_rank"] - rank_dist["min_rank"]).max())
    return stab, rank_dist


def main_formula(family, d, feats, model_cols, metric):
    bl = {c: resolve_baseline(FORCED_BASELINES[family].get(c), d[c].unique()) for c in feats + model_cols}
    terms = [_term(c, bl) for c in feats + model_cols]
    return f"Q('{metric}') ~ " + " + ".join(terms)


def coef_sign_stability(df, family, cfg_cols, B, frac, rng):
    feats = [c for c in PARAMS_PER_FAMILY[family] if c in df.columns and df[c].astype(str).nunique() > 1]
    model_cols = [c for c in ["player_1_args_model_name", "player_2_args_model_name"]
                  if c in df.columns and df[c].astype(str).nunique() > 1]
    configs = df["_cfg"].unique()
    k = max(1, int(round(len(configs) * frac)))

    rows, detail = [], []
    for metric in METRICS:
        d = df[[*feats, *model_cols, metric, "_cfg"]].copy()
        for c in feats + model_cols:
            d[c] = d[c].astype(str)
        formula = main_formula(family, d, feats, model_cols, metric)
        full = smf.ols(formula, data=d).fit()
        # only game-parameter coefficients (exclude model dummies + intercept)
        param_terms = [t for t in full.params.index
                       if t != "Intercept" and any(f in t for f in feats)]
        full_sign = {t: np.sign(full.params[t]) for t in param_terms}
        match = {t: 0 for t in param_terms}
        n_ok = 0
        for _ in range(B):
            sub_cfg = set(rng.choice(configs, size=k, replace=False))
            sd = d[d["_cfg"].isin(sub_cfg)]
            try:
                fit = smf.ols(formula, data=sd).fit()
            except Exception:
                continue
            n_ok += 1
            for t in param_terms:
                if t in fit.params and np.sign(fit.params[t]) == full_sign[t]:
                    match[t] += 1
        for t in param_terms:
            stab = match[t] / n_ok if n_ok else np.nan
            detail.append({"family": family, "metric": metric, "term": t,
                           "full_coef": float(full.params[t]), "sign_stability": stab})
        stabs = [match[t] / n_ok for t in param_terms] if n_ok else []
        rows.append({"family": family, "metric": metric, "n_param_coefs": len(param_terms),
                     "mean_sign_stability": float(np.mean(stabs)) if stabs else np.nan,
                     "min_sign_stability": float(np.min(stabs)) if stabs else np.nan,
                     "frac_coefs_ge_95": float(np.mean([s >= 0.95 for s in stabs])) if stabs else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(detail)


def run(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    rank_rows, rank_dists, sign_rows, sign_details = [], [], [], []
    for family in args.families:
        path = os.path.join(args.input_dir, f"{args.dataset}_{family}_with_stats.csv")
        if not os.path.exists(path):
            print(f"[skip] {family}: {path} not found")
            continue
        df = load_family(family, path)
        cfg_cols = [c for c in PARAMS_PER_FAMILY[family] if c in df.columns]
        df["_cfg"] = config_key(df, cfg_cols)

        stab, rank_dist = rank_stability(df, family, cfg_cols, args.B, args.frac, rng)
        rank_rows.append(stab); rank_dists.append(rank_dist)
        print(f"[rank] {family}: Spearman mean {stab['mean_spearman']:.3f} (p05 {stab['p05_spearman']:.3f}) "
              f"| Kendall mean {stab['mean_kendall']:.3f} | max rank change {stab['max_rank_change']:.0f}")

        srows, sdetail = coef_sign_stability(df, family, cfg_cols, args.B, args.frac, rng)
        sign_rows.append(srows); sign_details.append(sdetail)
        for _, r in srows.iterrows():
            print(f"[sign] {family}/{r.metric}: {r.frac_coefs_ge_95*100:.0f}% of {int(r.n_param_coefs)} "
                  f"coefs >=95% sign-stable (mean {r.mean_sign_stability:.3f}, min {r.min_sign_stability:.3f})")

    pd.DataFrame(rank_rows).to_csv(os.path.join(args.out, f"{args.dataset}_ranking_stability.csv"), index=False)
    pd.concat(rank_dists, ignore_index=True).to_csv(
        os.path.join(args.out, f"{args.dataset}_ranking_rank_distribution.csv"), index=False)
    pd.concat(sign_rows, ignore_index=True).to_csv(
        os.path.join(args.out, f"{args.dataset}_coef_sign_stability.csv"), index=False)
    pd.concat(sign_details, ignore_index=True).to_csv(
        os.path.join(args.out, f"{args.dataset}_coef_sign_detail.csv"), index=False)
    write_readme(pd.DataFrame(rank_rows), pd.concat(sign_rows, ignore_index=True), args)
    print(f"\nDone. Outputs in {args.out}/")


def write_readme(rank, sign, args):
    lines = ["# Robustness to configuration subsampling", "",
             f"Reproduce: `python analyze/subsampling_robustness.py --dataset {args.dataset} "
             f"--B {args.B} --frac {args.frac}`", "",
             f"Resample {int(args.frac*100)}% of configurations (no replacement), {args.B} draws, "
             f"seed {args.seed}. A *configuration* = a unique game-parameter combo.", "",
             "## Table 6 (model ranking) stability", "",
             "| Family | Spearman ρ (mean / p05) | Kendall τ (mean) | Max rank change |",
             "|---|---|---|---|"]
    for _, r in rank.iterrows():
        lines.append(f"| {r.family} | {r.mean_spearman:.3f} / {r.p05_spearman:.3f} | "
                     f"{r.mean_kendall:.3f} | {r.max_rank_change:.0f} |")
    lines += ["", "## Table 5 (parameter effects) sign stability", "",
              "| Family | Metric | #param coefs | % ≥95% sign-stable | mean | min |",
              "|---|---|---|---|---|---|"]
    for _, r in sign.iterrows():
        lines.append(f"| {r.family} | {r.metric} | {int(r.n_param_coefs)} | "
                     f"{r.frac_coefs_ge_95*100:.0f}% | {r.mean_sign_stability:.3f} | {r.min_sign_stability:.3f} |")
    lines += ["", "## Interpretation",
              "- **Table 6:** high Spearman/Kendall between subsampled and full model rankings ⇒ "
              "the relative model comparison is not an artifact of the configuration set.",
              "- **Table 5:** high per-coefficient sign stability ⇒ the direction of each parameter "
              "effect is preserved under subsampling. See `*_coef_sign_detail.csv` for any unstable "
              "coefficients (typically near-zero effects).",
              "", "Raw: `*_ranking_stability.csv`, `*_ranking_rank_distribution.csv`, "
              "`*_coef_sign_stability.csv`, `*_coef_sign_detail.csv`."]
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="robustness to configuration subsampling")
    ap.add_argument("--families", nargs="+", default=["bargaining", "negotiation", "persuasion"])
    ap.add_argument("--dataset", default="llm_vs_llm")
    ap.add_argument("--input-dir", default="output/configs", dest="input_dir")
    ap.add_argument("--out", default="output/subsampling_robustness")
    ap.add_argument("--B", type=int, default=200, help="number of subsamples")
    ap.add_argument("--frac", type=float, default=0.5, help="fraction of configurations per draw")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
