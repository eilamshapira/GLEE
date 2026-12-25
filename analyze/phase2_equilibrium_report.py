"""Equilibrium-adherence tables for the Phase-2 arms.

Consumes the outputs of ``analyze/equilibrium.py`` for ``llm_vs_llm_v2`` and
``llm_vs_llm`` (reference rows) and produces two compact tables:

  1. **Bargaining saturation table** — per thinking-dose ARM: share of proposer
     offers at the SPE (tolerance CLASS_TOL = 0.5% of the pie, as in
     analyze/equilibrium.py), responder decision-correct share, pooled
     SPE-optimality, and ns — ordered by the dose ladders, with the Phase-1
     o3-mini / gemini-1.5-flash values as reference rows.
     -> output/equilibrium/tables/phase2_saturation_table.{csv,md}

  2. **Persuasion distance table** (Best & Quigley, myopic + seller-knows-c,v) —
     per-arm realised sale/pooling rates vs. the equilibrium targets and the
     mean absolute per-game gaps.
     -> output/equilibrium/tables/phase2_persuasion_distance.{csv,md}

Usage:
    python analyze/phase2_equilibrium_report.py
"""

from __future__ import annotations

import os

import pandas as pd

EQ_DIR = "output/equilibrium"
TAB_DIR = os.path.join(EQ_DIR, "tables")

# Thinking-dose grouping of the Phase-2 arms.
THINKING_ARMS = {
    "g25-flash-t512", "g25-flash-default",
    "g35-flash-low", "g35-flash-high",
    "g31-pro-low", "g31-pro-high",
    "gpt-54-mini", "gpt-54-nano", "o3-mini",
}
NON_THINKING_ARMS = {
    "g25-flash-t0", "g35-flash-t0", "g25-flash-lite",
    "gpt-4o", "gpt-4o-mini", "llama-33-70b",
}

# Dose-ladder presentation order: within each family, thinking dose ascends.
LADDER = [
    ("gemini-2.5-flash ladder", ["g25-flash-t0", "g25-flash-t512", "g25-flash-default"]),
    ("gemini-3.5-flash ladder", ["g35-flash-t0", "g35-flash-low", "g35-flash-high"]),
    ("gemini-3.1-pro ladder", ["g31-pro-low", "g31-pro-high"]),
    ("reasoning (OpenAI)", ["gpt-54-nano", "gpt-54-mini", "o3-mini"]),
    ("non-thinking baselines", ["g25-flash-lite", "gpt-4o", "gpt-4o-mini", "llama-33-70b"]),
]
# Phase-1 (llm_vs_llm benchmark) reference models shown alongside.
OLD_REFS = ["o3-mini", "gemini-1.5-flash"]


def _extract(summary: pd.DataFrame, model: str) -> dict:
    """at-SPE / responder-correct / pooled SPE-optimality for one model."""
    prop = summary[(summary["node"] == "propose") & (summary["actor_model"] == model)]
    resp = summary[(summary["node"] == "respond") & (summary["actor_model"] == model)]
    if prop.empty and resp.empty:
        return {}
    n_off = int(prop["n"].iloc[0]) if len(prop) else 0
    n_resp = int(resp["n"].iloc[0]) if len(resp) else 0
    at_spe = float(prop["pct_at_spe"].iloc[0]) if len(prop) else float("nan")
    correct = float(resp["pct_correct"].iloc[0]) if len(resp) else float("nan")
    # pooled SPE-optimality = SPE-matching decisions / all decisions
    spe_opt = ((at_spe * n_off + correct * n_resp) / (n_off + n_resp)
               if (n_off + n_resp) else float("nan"))
    return dict(offers_at_spe=at_spe, n_offers=n_off,
                responder_correct=correct, n_responses=n_resp,
                spe_optimality=spe_opt)


def saturation_table() -> pd.DataFrame:
    new = pd.read_csv(os.path.join(EQ_DIR, "llm_vs_llm_v2_bargaining_decision_summary.csv"))
    old = pd.read_csv(os.path.join(EQ_DIR, "llm_vs_llm_bargaining_decision_summary.csv"))

    rows = []
    for group, arms in LADDER:
        for arm in arms:
            rec = _extract(new, arm)
            if not rec:
                continue
            rows.append(dict(group=group, arm=arm,
                             thinking=arm in THINKING_ARMS,
                             corpus="llm_vs_llm_v2", **rec))
    for ref in OLD_REFS:
        rec = _extract(old, ref)
        if rec:
            rows.append(dict(group="Phase 1 (reference)", arm=ref,
                             thinking=ref in THINKING_ARMS,
                             corpus="llm_vs_llm", **rec))
    return pd.DataFrame(rows)


def persuasion_table() -> pd.DataFrame:
    gl = pd.read_csv(os.path.join(
        EQ_DIR, "llm_vs_llm_v2_persuasion_game_level.csv"))
    order = [a for _, arms in LADDER for a in arms]

    g = gl.groupby("seller_model")
    tab = g.agg(
        n_games=("sale_rate", "size"),
        sale_rate=("sale_rate", "mean"),
        sale_star=("sale_prob_star", "mean"),
        sale_gap=("seller_adv", "mean"),
        abs_sale_gap=("seller_adv", lambda s: s.abs().mean()),
    )
    pool = gl.dropna(subset=["pooling_rate"]).groupby("seller_model")  # binary games only
    tab = tab.join(pool.agg(
        n_pooling_games=("pooling_rate", "size"),
        pooling_rate=("pooling_rate", "mean"),
        beta_star=("beta_star", "mean"),
        pooling_gap=("pooling_adv", "mean"),
        abs_pooling_gap=("pooling_adv", lambda s: s.abs().mean()),
    ))
    tab = tab.reindex([a for a in order if a in tab.index]).reset_index()
    tab = tab.rename(columns={"seller_model": "arm"})
    tab.insert(1, "thinking", tab["arm"].isin(THINKING_ARMS))
    return tab


def _write_md(df: pd.DataFrame, path: str, title: str, pct_cols: list[str],
              float_cols: list[str]):
    show = df.copy()
    for c in pct_cols:
        show[c] = show[c].map(lambda v: "--" if pd.isna(v) else f"{v:.1%}")
    for c in float_cols:
        show[c] = show[c].map(lambda v: "--" if pd.isna(v) else f"{v:.3f}")
    lines = [f"# {title}", "",
             "| " + " | ".join(show.columns) + " |",
             "|" + "|".join(["---"] * len(show.columns)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in show.to_numpy()]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  wrote {path}")


def main():
    os.makedirs(TAB_DIR, exist_ok=True)

    sat = saturation_table()
    csv_path = os.path.join(TAB_DIR, "phase2_saturation_table.csv")
    sat.to_csv(csv_path, index=False)
    print(f"  wrote {csv_path}")
    _write_md(sat, os.path.join(TAB_DIR, "phase2_saturation_table.md"),
              "Phase-2 bargaining saturation (interior CI+99 games; SPE tolerance "
              "±0.5% of the pie)",
              pct_cols=["offers_at_spe", "responder_correct", "spe_optimality"],
              float_cols=[])
    print("\nBargaining saturation table (interior, dose-ladder order):")
    with pd.option_context("display.width", 160, "display.max_columns", None):
        print(sat.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    pers = persuasion_table()
    csv_path = os.path.join(TAB_DIR, f"phase2_persuasion_distance.csv")
    pers.to_csv(csv_path, index=False)
    print(f"\n  wrote {csv_path}")
    _write_md(pers, os.path.join(TAB_DIR, f"phase2_persuasion_distance.md"),
              f"Phase-2 persuasion distance from Best & Quigley optimum "
              f"(; myopic + seller-knows-c,v)",
              pct_cols=[],
              float_cols=["sale_rate", "sale_star", "sale_gap", "abs_sale_gap",
                          "pooling_rate", "beta_star", "pooling_gap", "abs_pooling_gap"])
    print(f"\nPersuasion distance table ():")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(pers.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
