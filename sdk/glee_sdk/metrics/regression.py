"""Configuration- and opponent-controlled regressions and Meta-Game equilibrium analysis.

Requires ``pip install "glee-sdk[eval]"`` (``numpy``, ``pandas``, ``statsmodels``).
"""

from __future__ import annotations

import json
from typing import Any

from glee_sdk.configs import all_configs, canonicalize_value
from glee_sdk.engine.base import horizon_known

#: Canonical reference categories from Table ``tab:default_params`` of the GLEE paper.
DEFAULT_PARAM_BASELINES: dict[str, dict[str, str]] = {
    "bargaining": {
        "delta_1": "0.9",
        "delta_2": "0.9",
        "M": "10000",
        "market": "CI=True_MA=False_T=inf",
    },
    "negotiation": {
        "seller_value": "1",
        "buyer_value": "1",
        "M": "10000",
        "market": "CI=True_MA=False_T=1",
    },
    "persuasion": {
        "p": "0.5000",
        "v": "1.25",
        "M": "10000",
        "market": "CI=True_MT=binary_MYOPIC=False",
    },
}


def _require_eval_deps():
    try:
        import numpy as np
        import pandas as pd
        import statsmodels.api as sm
    except ImportError as exc:
        raise ImportError(
            "Statistical regression and meta-game tools require numpy, pandas, and statsmodels. "
            "Install with: pip install 'glee-sdk[eval]'"
        ) from exc
    return np, pd, sm


def _extract_param_features(family: str, args: dict[str, Any]) -> dict[str, str]:
    """Build categorical parameter features matching Appendix C.1 of the GLEE paper."""
    if family == "bargaining":
        t_lbl = str(int(args["max_rounds"])) if horizon_known(args["max_rounds"]) else "inf"
        ci = str(bool(args["complete_information"]))
        ma = str(bool(args["messages_allowed"]))
        return {
            "delta_1": str(canonicalize_value(float(args["delta_1"]))),
            "delta_2": str(canonicalize_value(float(args["delta_2"]))),
            "M": str(int(args["money_to_divide"])),
            "market": f"CI={ci}_MA={ma}_T={t_lbl}",
        }
    if family == "negotiation":
        t_lbl = str(int(args["max_rounds"])) if horizon_known(args["max_rounds"]) else "inf"
        ci = str(bool(args["complete_information"]))
        ma = str(bool(args["messages_allowed"]))
        return {
            "seller_value": str(canonicalize_value(float(args["seller_value"]))),
            "buyer_value": str(canonicalize_value(float(args["buyer_value"]))),
            "M": str(int(args["product_price_order"])),
            "market": f"CI={ci}_MA={ma}_T={t_lbl}",
        }
    if family == "persuasion":
        ci = str(bool(args["is_seller_know_cv"]))
        mt = str(args["seller_message_type"])
        myopic = str(bool(args.get("is_myopic", False)))
        return {
            "p": f"{float(args['p']):.4f}",
            "v": str(canonicalize_value(float(args["v"]))),
            "M": str(int(args["product_price"])),
            "market": f"CI={ci}_MT={mt}_MYOPIC={myopic}",
        }
    return {str(k): str(canonicalize_value(v)) for k, v in sorted(args.items())}


def _resolve_reference_agent(agents: list[str], requested: str | None) -> str:
    if requested is not None:
        if requested in agents:
            return requested
        req_low = requested.lower()
        for a in agents:
            if a.lower() == req_low or a.split("/")[-1].lower() == req_low:
                return a
    for a in agents:
        if a.lower() == "gpt-4o" or a.split("/")[-1].lower() == "gpt-4o":
            return a
    return agents[0]


def _encode_with_baselines(
    pd: Any,
    param_df: Any,
    family: str,
) -> tuple[Any, dict[str, str]]:
    """One-hot encode parameter columns dropping the paper's canonical baseline per feature."""
    baselines = DEFAULT_PARAM_BASELINES.get(family, {})
    used_refs: dict[str, str] = {}
    blocks = []
    for col in param_df.columns:
        dummies = pd.get_dummies(param_df[col], prefix=col, dtype=float)
        levels = sorted(param_df[col].dropna().unique().tolist())
        if not levels:
            continue
        pref = baselines.get(col)
        ref_lvl = pref if pref in levels else levels[0]
        used_refs[col] = ref_lvl
        drop_col = f"{col}_{ref_lvl}"
        if drop_col in dummies.columns:
            dummies = dummies.drop(columns=[drop_col])
        blocks.append(dummies)
    if not blocks:
        return pd.DataFrame(index=param_df.index), used_refs
    return pd.concat(blocks, axis=1), used_refs


def fit_controlled_regression(
    games: Any,
    *,
    family: str,
    metric: str = "player_1_self_gain",
    reference_agent: str | None = None,
    included_only: bool = True,
    spec_mode: str = "pooled",
    cluster_se: bool = True,
    return_details: bool = False,
) -> Any:
    """Fit OLS controlling for game parameters, focal agent, and opponent.

    Args:
        games: ``pandas.DataFrame`` or list of canonical game row dicts (from ``GleeDataset.games()``).
        family: Game family to filter and model (``"bargaining"``, ``"negotiation"``, ``"persuasion"``).
        metric: Target column (``"player_1_self_gain"``, ``"player_2_self_gain"``,
            ``"efficiency"``, or ``"fairness"``).
        reference_agent: Focal agent used as the 0.0 reference category (matched
            case-insensitively; defaults to ``"gpt-4o"`` / ``"GPT-4o"`` when present).
        included_only: Filter to ``included_in_main_analysis == True`` when column exists.
        spec_mode:
            - ``"pooled"`` (default): composite ``market`` feature + remaining
              game parameters (referenced to ``Table default_params``) + focal &
              opponent fixed effects.
            - ``"full_interactions"``: saturated configuration-cell fixed effects
              (full Cartesian interaction of all game parameters) + focal & opponent
              fixed effects.
        cluster_se: Compute configuration-clustered standard errors (default ``True``;
            set ``False`` for homoskedastic iid OLS standard errors).
        return_details: If ``True``, return a dictionary with ``agent_effects``,
            ``parameter_effects``, ``r2``, ``adj_r2``, ``n_obs``, ``n_clusters``,
            ``ols_result``, and ``predict_grid``. Regardless, ``agent_effects.attrs``
            carries these summary attributes.
    """
    np, pd, sm = _require_eval_deps()
    df = pd.DataFrame(games) if not hasattr(games, "columns") else games.copy()
    if included_only and "included_in_main_analysis" in df.columns:
        df = df[df["included_in_main_analysis"].astype(bool)]
    df = df[(df["game_family"] == family) & df[metric].notna()].copy()
    if df.empty:
        raise ValueError(f"No valid rows for family={family!r}, metric={metric!r}")

    if metric == "player_2_self_gain":
        focal_col, opp_col = "player_2_id", "player_1_id"
    else:
        focal_col, opp_col = "player_1_id", "player_2_id"

    param_rows = [
        _extract_param_features(
            family,
            json.loads(r) if isinstance(r, str) else dict(r),
        )
        for r in df["game_args_json"]
    ]
    param_df = pd.DataFrame(param_rows, index=df.index)

    agents = sorted(df[focal_col].dropna().unique().tolist())
    ref = _resolve_reference_agent(agents, reference_agent)

    focal_dummies = pd.get_dummies(df[focal_col], prefix="focal", dtype=float)
    ref_col = f"focal_{ref}"
    if ref_col in focal_dummies.columns:
        focal_dummies = focal_dummies.drop(columns=[ref_col])

    opp_agents = sorted(df[opp_col].dropna().unique().tolist())
    opp_ref = _resolve_reference_agent(opp_agents, reference_agent)
    opp_dummies = pd.get_dummies(df[opp_col], prefix="opp", dtype=float)
    opp_ref_col = f"opp_{opp_ref}"
    if opp_ref_col in opp_dummies.columns:
        opp_dummies = opp_dummies.drop(columns=[opp_ref_col])
    elif len(opp_dummies.columns) > 0:
        opp_dummies = opp_dummies.iloc[:, 1:]

    if spec_mode == "full_interactions":
        cell_keys = param_df.apply(lambda r: "|".join(f"{k}={v}" for k, v in r.items()), axis=1)
        param_dummies = pd.get_dummies(cell_keys, prefix="cell", drop_first=True, dtype=float)
        used_refs = {"cell": sorted(cell_keys.unique().tolist())[0]}
    else:
        param_dummies, used_refs = _encode_with_baselines(pd, param_df, family)

    X = pd.concat([param_dummies, opp_dummies, focal_dummies], axis=1)
    X = sm.add_constant(X, has_constant="add")
    y = df[metric].astype(float)

    n_clusters = int(df["config_hash"].nunique()) if "config_hash" in df.columns else 1
    if cluster_se and n_clusters >= 2:
        fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["config_hash"]})
    else:
        fit = sm.OLS(y, X).fit()

    agent_rows = [
        {
            "agent": ref,
            "coef": 0.0,
            "se": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "is_reference": True,
        }
    ]
    for ag in agents:
        if ag == ref:
            continue
        col = f"focal_{ag}"
        coef = float(fit.params.get(col, np.nan))
        se = float(fit.bse.get(col, np.nan))
        pval = float(fit.pvalues.get(col, np.nan))
        agent_rows.append(
            {
                "agent": ag,
                "coef": coef,
                "se": se,
                "ci_low": coef - 1.96 * se,
                "ci_high": coef + 1.96 * se,
                "p_value": pval,
                "is_reference": False,
            }
        )
    agent_df = pd.DataFrame(agent_rows).sort_values("coef", ascending=False).reset_index(drop=True)

    param_effect_rows = []
    for col in param_dummies.columns:
        coef = float(fit.params.get(col, np.nan))
        se = float(fit.bse.get(col, np.nan))
        pval = float(fit.pvalues.get(col, np.nan))
        param_effect_rows.append(
            {
                "term": col,
                "coef": coef,
                "se": se,
                "ci_low": coef - 1.96 * se,
                "ci_high": coef + 1.96 * se,
                "p_value": pval,
            }
        )
    param_effects_df = pd.DataFrame(param_effect_rows)

    def predict_grid(focal_agent: str, opponent_agent: str | None = None, preset: str = "paper") -> float:
        """Predict mean outcome for ``(focal_agent, opponent_agent)`` across all configs in ``preset``."""
        opp_use = opponent_agent or opp_ref
        cfgs = all_configs(family, preset=preset)
        g_rows = pd.DataFrame([_extract_param_features(family, c) for c in cfgs])
        X_pred = pd.DataFrame(0.0, index=range(len(cfgs)), columns=X.columns)
        if "const" in X_pred.columns:
            X_pred["const"] = 1.0
        if spec_mode == "full_interactions":
            ck = g_rows.apply(lambda r: "cell_" + "|".join(f"{k}={v}" for k, v in r.items()), axis=1)
            for idx_r, cname in enumerate(ck):
                if cname in X_pred.columns:
                    X_pred.loc[idx_r, cname] = 1.0
        else:
            for pcol in g_rows.columns:
                for idx_r, val in enumerate(g_rows[pcol]):
                    cname = f"{pcol}_{val}"
                    if cname in X_pred.columns:
                        X_pred.loc[idx_r, cname] = 1.0
        fcol = f"focal_{focal_agent}"
        if fcol in X_pred.columns:
            X_pred[fcol] = 1.0
        ocol = f"opp_{opp_use}"
        if ocol in X_pred.columns:
            X_pred[ocol] = 1.0
        preds = fit.predict(X_pred)
        return float(np.mean(preds))

    details = {
        "agent_effects": agent_df,
        "parameter_effects": param_effects_df,
        "reference_agent": ref,
        "reference_parameters": used_refs,
        "r2": float(fit.rsquared),
        "adj_r2": float(fit.rsquared_adj),
        "n_obs": int(fit.nobs),
        "n_clusters": n_clusters,
        "ols_result": fit,
        "predict_grid": predict_grid,
    }
    agent_df.attrs.update(
        {
            "reference_agent": ref,
            "reference_parameters": used_refs,
            "r2": float(fit.rsquared),
            "adj_r2": float(fit.rsquared_adj),
            "n_obs": int(fit.nobs),
            "n_clusters": n_clusters,
            "parameter_effects": param_effects_df,
        }
    )
    return details if return_details else agent_df


def solve_metagame(
    games: Any,
    *,
    family: str,
    candidate_agents: list[str] | None = None,
    included_only: bool = True,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute empirical payoff matrices, pure-strategy Nash equilibria, and bootstrap survival (§4.2)."""
    np, pd, _ = _require_eval_deps()
    df = pd.DataFrame(games) if not hasattr(games, "columns") else games.copy()
    if included_only and "included_in_main_analysis" in df.columns:
        df = df[df["included_in_main_analysis"].astype(bool)]
    df = df[df["game_family"] == family].copy()
    if candidate_agents is not None:
        allowed = set(candidate_agents)
        df = df[df["player_1_id"].isin(allowed) & df["player_2_id"].isin(allowed)]

    agents = sorted(
        candidate_agents
        if candidate_agents is not None
        else sorted(set(df["player_1_id"].dropna()) & set(df["player_2_id"].dropna()))
    )
    if not agents:
        raise ValueError("No candidate agents found for meta-game analysis")

    idx = {a: i for i, a in enumerate(agents)}
    n = len(agents)

    def _payoff_matrices(sub_df: Any) -> tuple[Any, Any]:
        p1_mat = np.full((n, n), np.nan)
        p2_mat = np.full((n, n), np.nan)
        grouped = sub_df.groupby(["player_1_id", "player_2_id"], observed=False)
        for (a1, a2), grp in grouped:
            if a1 in idx and a2 in idx:
                p1_mat[idx[a1], idx[a2]] = grp["player_1_self_gain"].mean()
                p2_mat[idx[a1], idx[a2]] = grp["player_2_self_gain"].mean()
        return p1_mat, p2_mat

    def _pure_equilibria(p1_mat: Any, p2_mat: Any) -> list[tuple[int, int]]:
        eqs: list[tuple[int, int]] = []
        for i in range(n):
            for j in range(n):
                if np.isnan(p1_mat[i, j]) or np.isnan(p2_mat[i, j]):
                    continue
                col_vals = p1_mat[:, j]
                row_vals = p2_mat[i, :]
                if np.all(np.isnan(col_vals)) or np.all(np.isnan(row_vals)):
                    continue
                if p1_mat[i, j] >= np.nanmax(col_vals) - 1e-12 and p2_mat[i, j] >= np.nanmax(row_vals) - 1e-12:
                    eqs.append((i, j))
        return eqs

    p1_full, p2_full = _payoff_matrices(df)
    base_eqs = _pure_equilibria(p1_full, p2_full)

    rng = np.random.default_rng(seed)
    unique_cfgs = df["config_hash"].unique()
    survival_counts: dict[tuple[int, int], int] = {eq: 0 for eq in base_eqs}
    if n_bootstrap > 0 and len(unique_cfgs) > 0 and base_eqs:
        by_cfg = {c: grp for c, grp in df.groupby("config_hash")}
        for _ in range(n_bootstrap):
            sampled_cfgs = rng.choice(unique_cfgs, size=len(unique_cfgs), replace=True)
            boot_df = pd.concat([by_cfg[c] for c in sampled_cfgs], ignore_index=True)
            bp1, bp2 = _payoff_matrices(boot_df)
            boot_eqs = set(_pure_equilibria(bp1, bp2))
            for eq in base_eqs:
                if eq in boot_eqs:
                    survival_counts[eq] += 1

    equilibria_records = []
    for i, j in base_eqs:
        alt_p1 = [p1_full[k, j] for k in range(n) if k != i and not np.isnan(p1_full[k, j])]
        alt_p2 = [p2_full[i, k] for k in range(n) if k != j and not np.isnan(p2_full[i, k])]
        margin_p1 = (max(alt_p1) - p1_full[i, j]) if alt_p1 else 0.0
        margin_p2 = (max(alt_p2) - p2_full[i, j]) if alt_p2 else 0.0
        equilibria_records.append(
            {
                "alice_agent": agents[i],
                "bob_agent": agents[j],
                "alice_payoff": float(p1_full[i, j]),
                "bob_payoff": float(p2_full[i, j]),
                "alice_best_alternative_delta": float(margin_p1),
                "bob_best_alternative_delta": float(margin_p2),
                "bootstrap_survival": (
                    survival_counts[(i, j)] / n_bootstrap if n_bootstrap > 0 else None
                ),
            }
        )

    return {
        "agents": agents,
        "alice_payoff_matrix": p1_full,
        "bob_payoff_matrix": p2_full,
        "pure_equilibria": equilibria_records,
    }
