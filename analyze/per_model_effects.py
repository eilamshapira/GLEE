"""
Do the directional effects of the game parameters hold for each individual model?

For each family × metric × game-parameter level, we compare the sign of the
AGGREGATE effect (pooled over all models) with the sign of the SAME effect estimated
within each individual model's games, and report the consistency rate (share of
models whose effect has the aggregate sign), plus the share whose *significant*
effect agrees.

Construction: a focal-player long table (one row per (game, focal player)) carrying
the focal model, its self-gain, and the game-level efficiency/fairness. Aggregate
fit = all rows (game params + focal-model control). Per-model fit = rows with
focal==M (i.e. games that model played), game params only.

Reuses analyze/interactions_ci.py. Outputs (gitignored under output/): a per-effect
consistency table, a per-model sign detail table, a summary, and a README.

Usage:
    python analyze/per_model_effects.py                      # llm_vs_llm, all families
    python analyze/per_model_effects.py --min-games 150
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.append(os.path.dirname(__file__))
from interactions_ci import (load_family, PARAMS_PER_FAMILY, FORCED_BASELINES,
                             resolve_baseline, _term, _pretty)

METRICS = ["self_gain", "efficiency", "fairness"]  # self_gain = focal player's gain


def focal_long(df):
    """One row per (game, focal player): focal model, self_gain(focal), efficiency, fairness, params."""
    param_cols = [c for c in df.columns if c.startswith("game_args_")]
    base = df[param_cols + ["efficiency", "fairness"]].reset_index(drop=True)
    a = base.copy()
    a["focal_model"] = df["player_1_args_model_name"].values
    a["self_gain"] = df["alice_self_gain"].values
    b = base.copy()
    b["focal_model"] = df["player_2_args_model_name"].values
    b["self_gain"] = df["bob_self_gain"].values
    return pd.concat([a, b], ignore_index=True)


def fit_signs(data, family, feats, metric, with_model_control=False):
    d = data.copy()
    for c in feats:
        d[c] = d[c].astype(str)
    bl = {c: resolve_baseline(FORCED_BASELINES[family].get(c), d[c].unique()) for c in feats}
    terms = [_term(c, bl) for c in feats]
    if with_model_control and d["focal_model"].nunique() > 1:
        terms.append("C(focal_model)")
    formula = f"Q('{metric}') ~ " + " + ".join(terms)
    res = smf.ols(formula, data=d).fit()
    param_terms = [t for t in res.params.index if t != "Intercept" and "focal_model" not in t]
    return {t: (np.sign(res.params[t]), res.pvalues[t]) for t in param_terms}


def run(args):
    os.makedirs(args.out, exist_ok=True)
    eff_rows, detail_rows, summary_rows = [], [], []

    for family in args.families:
        path = os.path.join(args.input_dir, f"{args.dataset}_{family}_with_stats.csv")
        if not os.path.exists(path):
            print(f"[skip] {family}: {path} not found")
            continue
        df = load_family(family, path)
        long = focal_long(df)
        feats = [c for c in PARAMS_PER_FAMILY[family] if c in long.columns and long[c].astype(str).nunique() > 1]
        models = [m for m, n in long["focal_model"].value_counts().items() if n >= args.min_games]

        for metric in METRICS:
            agg = fit_signs(long, family, feats, metric, with_model_control=True)
            # per-model signs
            per_model = {}
            for m in models:
                sub = long[long["focal_model"] == m]
                fm = [c for c in feats if sub[c].astype(str).nunique() > 1]
                try:
                    per_model[m] = fit_signs(sub, family, fm, metric)
                except Exception:
                    per_model[m] = {}

            for term, (agg_sign, agg_p) in agg.items():
                signs = [per_model[m][term][0] for m in models if term in per_model[m]]
                sigsigns = [per_model[m][term][0] for m in models
                            if term in per_model[m] and per_model[m][term][1] < 0.05]
                n_eval = len(signs)
                consistency = np.mean([s == agg_sign for s in signs]) if n_eval else np.nan
                sig_consistency = (np.mean([s == agg_sign for s in sigsigns]) if sigsigns else np.nan)
                eff_rows.append({
                    "family": family, "metric": metric, "effect": _pretty(term),
                    "agg_sign": int(agg_sign), "agg_pval": agg_p, "n_models_eval": n_eval,
                    "consistency_rate": consistency, "n_sig_models": len(sigsigns),
                    "sig_consistency_rate": sig_consistency,
                    "majority_holds": bool(consistency >= 0.5) if n_eval else None,
                })
                for m in models:
                    if term in per_model[m]:
                        detail_rows.append({"family": family, "metric": metric, "effect": _pretty(term),
                                            "model": m, "model_sign": int(per_model[m][term][0]),
                                            "agrees": bool(per_model[m][term][0] == agg_sign),
                                            "model_pval": per_model[m][term][1]})

    eff = pd.DataFrame(eff_rows)
    eff.to_csv(os.path.join(args.out, f"{args.dataset}_effect_consistency.csv"), index=False)
    pd.DataFrame(detail_rows).to_csv(os.path.join(args.out, f"{args.dataset}_per_model_signs.csv"), index=False)

    for (family, metric), g in eff.groupby(["family", "metric"]):
        summary_rows.append({
            "family": family, "metric": metric, "n_effects": len(g),
            "mean_consistency": g["consistency_rate"].mean(),
            "frac_effects_majority": (g["consistency_rate"] >= 0.5).mean(),
            "frac_effects_ge_80pct": (g["consistency_rate"] >= 0.8).mean(),
        })
        print(f"[ok] {family}/{metric}: {len(g)} effects | mean consistency "
              f"{g['consistency_rate'].mean():.2f} | majority holds for "
              f"{(g['consistency_rate']>=0.5).mean()*100:.0f}% | ≥80% for "
              f"{(g['consistency_rate']>=0.8).mean()*100:.0f}%")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(args.out, f"{args.dataset}_summary.csv"), index=False)
    write_readme(summary, eff, args)
    print(f"\nDone. Outputs in {args.out}/")


def write_readme(summary, eff, args):
    lines = ["# Do directional effects hold per model?", "",
             f"Reproduce: `python analyze/per_model_effects.py --dataset {args.dataset} "
             f"--min-games {args.min_games}`", "",
             "For each parameter effect we compare its aggregate sign to the sign estimated "
             "within each model's own games; *consistency* = share of models with the aggregate "
             "sign. self_gain = the focal player's own gain.", "",
             "## Summary (share of effects whose direction holds across models)", "",
             "| Family | Metric | #effects | Mean consistency | Majority (≥50%) | Strong (≥80%) |",
             "|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r.family} | {r.metric} | {int(r.n_effects)} | {r.mean_consistency:.2f} | "
                     f"{r.frac_effects_majority*100:.0f}% | {r.frac_effects_ge_80pct*100:.0f}% |")
    # highlight the least-consistent effects
    worst = eff.sort_values("consistency_rate").head(8)
    lines += ["", "## Least-consistent effects", "",
              "| Family | Metric | Effect | Agg sign | Consistency |", "|---|---|---|---|---|"]
    for _, r in worst.iterrows():
        lines.append(f"| {r.family} | {r.metric} | {r.effect} | {r.agg_sign:+d} | {r.consistency_rate:.2f} |")
    lines += ["", "## Interpretation",
              "High mean consistency / high 'majority holds' ⇒ the paper's directional claims are "
              "not aggregation artifacts; they hold for individual models too. Effects with low "
              "consistency are typically small/near-zero and should be stated as aggregate-only. "
              "Per-model signs: `*_per_model_signs.csv`; per-effect: `*_effect_consistency.csv`."]
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="per-model directional-effect consistency")
    ap.add_argument("--families", nargs="+", default=["bargaining", "negotiation", "persuasion"])
    ap.add_argument("--dataset", default="llm_vs_llm")
    ap.add_argument("--input-dir", default="output/configs", dest="input_dir")
    ap.add_argument("--out", default="output/per_model_effects")
    ap.add_argument("--min-games", type=int, default=150, dest="min_games",
                    help="min games for a model to be evaluated")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
