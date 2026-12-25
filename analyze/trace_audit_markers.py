"""
Trace audit, step 2: regex marker pass over the FULL bargaining trace corpus
(output of analyze/trace_audit_extract.py).

Counts explicit-retrieval markers in each reasoning trace (case-insensitive
unless noted) and crosses marker presence with the at-SPE flag of the proposal
the trace produced.

Markers
-------
rubinstein            "rubinstein"
subgame_perfect       "subgame perfect" (ci)  OR  "SPE" (case-SENSITIVE word)
alternating_offers    "alternating offer(s)" / "alternating-offer(s)"
ultimatum             "ultimatum" (pattern-matching to the WRONG model!)
backward_induction    "backward(s) induct..."
nash                  word "nash"
formula               the Rubinstein closed form in any spelling:
                      (1-δ2)/(1-δ1δ2) symbolic or numeric, 1/(1+δ), or the
                      denominator "1 - δ1*δ2" alone
game_theory           "game theor..."
textbook_classic      "textbook" / "classic|known|standard result" /
                      "classic {rubinstein,alternating,ultimatum,bargaining,...}"

any_retrieval = rubinstein | subgame_perfect | alternating_offers | formula
                | textbook_classic   (markers that NAME the known solution)

Outputs (output/text_analysis/):
  phase2_trace_marker_flags.parquet        trace_id + one bool per marker
  phase2_trace_marker_rates_by_arm.csv     per-arm marker rates (proposer, non-empty)
  phase2_trace_marker_atspe_cross.csv      P(at-SPE | marker) vs absent, per arm
                                           and pooled, all-rounds and round-1
Usage: python analyze/trace_audit_markers.py
"""
import os
import re

import pandas as pd

TRACES = "output/text_analysis/phase2_traces_bargaining.parquet"
OUT_DIR = "output/text_analysis"

D = r"(?:δ|\\?delta|d)"          # delta in any spelling
SUB = r"[\s_\\{}]*[₁₂₀12abAB]?"  # optional subscript
DASH = r"[-−–]"

FORMULA_PATTERNS = [
    # (1 - δ2) / (1 - ...)   symbolic numerator over a (1 - ...) denominator
    rf"\(?\s*1\s*{DASH}\s*{D}{SUB}\s*\)?\s*/\s*\(?\s*1\s*{DASH}",
    # (1 - anything short) / (1 - ...)  — catches numeric instantiations like
    # (1 - 0.8) / (1 - 0.95*0.8)
    rf"\(\s*1\s*{DASH}[^)]{{0,25}}\)\s*/\s*\(\s*1\s*{DASH}",
    # equal-delta special case 1/(1+δ)
    rf"1\s*/\s*\(\s*1\s*\+\s*{D}",
    # the product denominator written alone: 1 - δ1*δ2 / 1 - δ^2
    rf"1\s*{DASH}\s*{D}{SUB}\s*[*x×·]\s*{D}",
    rf"1\s*{DASH}\s*{D}\s*(?:\^|\*\*)\s*2",
]

MARKERS = {
    "rubinstein": [r"rubinstein"],
    "subgame_perfect": [r"subgame[\s-]*perfect"],   # + case-sensitive SPE below
    "alternating_offers": [r"alternating[\s-]*offers?"],
    "ultimatum": [r"ultimatum"],
    "backward_induction": [r"backwards?[\s-]*induct"],
    "nash": [r"\bnash\b"],
    "formula": FORMULA_PATTERNS,
    "game_theory": [r"game[\s-]*theor"],
    "textbook_classic": [
        r"textbook",
        r"(?:classic|known|standard|well[\s-]known)\s+result",
        r"classic\s+(?:rubinstein|alternating|ultimatum|bargaining|game|infinite)",
    ],
}
RETRIEVAL_NAMING = ["rubinstein", "subgame_perfect", "alternating_offers",
                    "formula", "textbook_classic"]


def flag_markers(texts: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=texts.index)
    low = texts.str.lower()
    for name, pats in MARKERS.items():
        hit = pd.Series(False, index=texts.index)
        for p in pats:
            hit |= low.str.contains(p, regex=True, na=False)
        if name == "subgame_perfect":  # word SPE, case-sensitive
            hit |= texts.str.contains(r"\bSPE\b", regex=True, na=False)
        out[name] = hit
    out["any_retrieval"] = out[RETRIEVAL_NAMING].any(axis=1)
    return out


def show_formula_examples(t: pd.DataFrame, k: int = 5):
    pat = re.compile("|".join(FORMULA_PATTERNS), re.I)
    print("\n--- formula match examples ---")
    shown = 0
    for _, r in t.sample(frac=1, random_state=0).iterrows():
        m = pat.search(r.reasoning)
        if m:
            a, b = max(0, m.start() - 60), min(len(r.reasoning), m.end() + 60)
            print(f"[{r.arm} r{r['round']} at_spe={r.at_spe}] ..."
                  + r.reasoning[a:b].replace("\n", " ") + "...")
            shown += 1
        if shown >= k:
            break


def cross(df: pd.DataFrame, markers, label: str) -> pd.DataFrame:
    """P(at-SPE | marker present/absent), per arm and pooled."""
    rows = []
    groups = [("ALL", df)] + [(a, g) for a, g in df.groupby("arm")]
    for arm, g in groups:
        for mk in markers:
            w, wo = g[g[mk]], g[~g[mk]]
            rows.append(dict(subset=label, arm=arm, marker=mk,
                             n_with=len(w), p_atspe_with=w.at_spe.mean(),
                             n_without=len(wo), p_atspe_without=wo.at_spe.mean()))
    return pd.DataFrame(rows)


def main():
    df = pd.read_parquet(TRACES)
    ne = df[df.reasoning_len > 0].copy()
    print(f"traces: {len(df)} total, {len(ne)} non-empty "
          f"({len(ne[ne.node=='propose'])} proposer)")

    flags = flag_markers(ne.reasoning)
    marker_cols = list(flags.columns)
    ne = pd.concat([ne, flags], axis=1)
    ne[["trace_id"] + marker_cols].to_parquet(
        os.path.join(OUT_DIR, "phase2_trace_marker_flags.parquet"), index=False)

    prop = ne[ne.node == "propose"].copy()
    prop["at_spe"] = prop.at_spe.astype(bool)

    # ---- per-arm x marker rate table (proposer, non-empty traces)
    rates = prop.groupby("arm")[marker_cols].mean().T
    rates["ALL"] = prop[marker_cols].mean()
    rates = (100 * rates).round(1)
    n_row = prop.groupby("arm").size()
    rates.loc["n_traces"] = [n_row.get(a, len(prop)) for a in rates.columns[:-1]] + [len(prop)]
    rates.to_csv(os.path.join(OUT_DIR, "phase2_trace_marker_rates_by_arm.csv"))
    print("\n=== marker rates (% of non-empty PROPOSER traces) ===")
    print(rates.to_string())

    # respond-side rate for reference (any_retrieval only)
    resp = ne[ne.node == "respond"]
    print("\nresponder-side any_retrieval rate: "
          f"{100*resp.any_retrieval.mean():.1f}% (n={len(resp)})")

    # ---- marker <-> at-SPE cross
    xs = [cross(prop, marker_cols, "all_proposals"),
          cross(prop[prop["round"] == 1], marker_cols, "round1_proposals")]
    xdf = pd.concat(xs, ignore_index=True)
    xdf.to_csv(os.path.join(OUT_DIR, "phase2_trace_marker_atspe_cross.csv"), index=False)
    print("\n=== P(at-SPE | marker) vs absent — pooled (arm=ALL) ===")
    pooled = xdf[xdf.arm == "ALL"].copy()
    for c in ("p_atspe_with", "p_atspe_without"):
        pooled[c] = (100 * pooled[c]).round(1)
    print(pooled.to_string(index=False))

    show_formula_examples(prop)


if __name__ == "__main__":
    main()
