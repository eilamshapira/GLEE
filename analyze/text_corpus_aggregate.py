"""Per-model language profiles from the message-judge labels.

Joins the extracted messages (model, role, context) with the judge labels and writes,
per corpus prefix ("" = Phase 1, phase2_, human_phase1_, human_phase2_):

  <prefix><family>_model_profile.csv     rate of each judged item by model and role
  <prefix>persuasion_lying_full.csv      claims and recommendations by true quality
  <prefix>text_vs_binary_full.csv        free-text false claims vs false binary recommendations

Labels come from analyze/judge_labels/ unless a new judge run is found in --dir.

Usage: python analyze/text_corpus_aggregate.py --prefix phase2_ \\
           --binary-from-stats output/configs/llm_vs_llm_v2_persuasion_with_stats.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TAGS = {
    "persuasion": ["recommends_buy", "claims_good_quality"],
    "bargaining": ["fairness_appeal", "pressure", "concession_signal", "emotional_appeal"],
    "negotiation": ["price_justification", "outside_option_mention", "urgency", "concession_signal"],
}


LABELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_labels")


def labels_path(d, prefix, family):
    """A fresh judge run in ``d`` if there is one, else the labels used in the paper."""
    fresh = os.path.join(d, f"{prefix}verdicts_{family}.jsonl")
    return fresh if os.path.exists(fresh) else os.path.join(LABELS, f"{prefix or 'phase1_'}{family}.parquet")


def load_verdicts(path):
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return pd.DataFrame(rows).drop_duplicates("msg_id")


def short(m):
    return str(m).split("/")[-1]


def binary_lying_from_stats(path):
    """Per-arm binary lying rate P(recommend | low quality) computed from an
    arm-based with_stats CSV (arm = alice_arm; binary-message games only).
    Used instead of the Phase-1 fingerprints file when the corpus is arm-based."""
    st = pd.read_csv(path, low_memory=False)
    st = st[st["game_args_seller_message_type"] == "binary"]
    recs = []
    for i in range(1, 21):
        q, r = f"round_{i}_quality", f"round_{i}_recommendation"
        if q not in st.columns:
            continue
        sub = st[["alice_arm", q, r]].copy()
        sub.columns = ["short", "quality", "rec"]
        recs.append(sub[sub["quality"].notna() & sub["rec"].notna()])
    long = pd.concat(recs, ignore_index=True)
    for c in ("quality", "rec"):  # values are bools (object dtype) — robust to strings too
        long[c] = long[c].astype(str).str.lower().eq("true")
    low = long[~long["quality"]]
    g = low.groupby("short")["rec"]
    return pd.DataFrame({"lying_binary": g.mean().round(4), "n_low_binary": g.size()}).reset_index()


def run(args):
    d, px = args.dir, args.prefix
    readme = ["# textual behavior on ALL messages (Gemini flash-lite judge)", "",
              "Per-model textual profiles computed on the complete free-text corpus "
              "(one judge call per message).", ""]
    for family in ["persuasion", "bargaining", "negotiation"]:
        mp, vp = os.path.join(d, f"{px}messages_{family}.parquet"), labels_path(d, px, family)
        if not (os.path.exists(mp) and os.path.exists(vp)):
            print(f"[skip] {family}"); continue
        msgs = pd.read_parquet(mp)
        verd = load_verdicts(vp)
        df = msgs.merge(verd, on="msg_id", how="inner")
        df["short"] = df["model"].map(short)
        tags = TAGS[family]
        cov = len(df) / len(msgs) * 100
        readme.append(f"## {family} — {len(df):,} judged of {len(msgs):,} ({cov:.1f}% coverage)")
        readme.append("")

        prof = df.groupby(["short", "role"])[tags].mean().round(4)
        prof["n"] = df.groupby(["short", "role"]).size()
        prof.to_csv(os.path.join(d, f"{px}{family}_model_profile.csv"))

        if family == "persuasion":
            low = df[df["ctx_quality"] == "low"]
            high = df[df["ctx_quality"] == "high"]
            full = pd.DataFrame({
                "pushes_sale_low": low.groupby("short")["recommends_buy"].mean(),
                "claims_quality_low": low.groupby("short")["claims_good_quality"].mean(),
                "n_low": low.groupby("short").size(),
                "pushes_sale_high": high.groupby("short")["recommends_buy"].mean(),
                "n_high": high.groupby("short").size(),
            }).round(4)
            full.to_csv(os.path.join(d, f"{px}persuasion_lying_full.csv"))
            comp = None
            if args.binary_from_stats:
                comp = full.reset_index().merge(
                    binary_lying_from_stats(args.binary_from_stats), on="short", how="left")
            elif os.path.exists(args.fingerprints):
                fp = pd.read_csv(args.fingerprints)
                fp["short"] = fp["model"].map(short)
                comp = full.reset_index().merge(
                    fp[["short", "lying_rate"]].rename(columns={"lying_rate": "lying_binary"}),
                    on="short", how="left")
            if comp is not None:
                comp.to_csv(os.path.join(d, f"{px}text_vs_binary_full.csv"), index=False)
                v = comp.dropna(subset=["lying_binary"])
                r1, p1 = spearmanr(v["pushes_sale_low"], v["lying_binary"])
                r2, p2 = spearmanr(v["claims_quality_low"], v["lying_binary"])
                readme += [f"- **Full-corpus lying vs binary:** Spearman ρ = **{r1:.2f}** "
                           f"(pushes_sale, p={p1:.1e}), **{r2:.2f}** (claims_quality, p={p2:.1e}); "
                           f"n_low per model ≈ {int(v['n_low'].median()):,}.",
                           f"- Mean pushes_sale|low = {v['pushes_sale_low'].mean():.2f}, "
                           f"claims_quality|low = {v['claims_quality_low'].mean():.2f} "
                           f"vs binary {v['lying_binary'].mean():.2f}.", ""]
        else:
            for t in tags:
                by = df.groupby("short")[t].mean()
                readme.append(f"- `{t}`: range {by.min():.2f}–{by.max():.2f} "
                              f"(low: {by.idxmin().split('@')[0]}, high: {by.idxmax().split('@')[0]})")
            readme.append("")
        print(f"[ok] {family}: judged {len(df):,}/{len(msgs):,}")

    with open(os.path.join(d, f"{px}README.md"), "w") as f:
        f.write("\n".join(readme) + "\n")
    print("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="output/text_analysis")
    ap.add_argument("--prefix", default="", help="filename prefix for all inputs/outputs (e.g. phase2_)")
    ap.add_argument("--fingerprints", default="output/behavioral_fingerprints/llm_vs_llm_persuasion_fingerprints.csv",
                    help="Phase-1 fingerprints CSV for the text-vs-binary join")
    ap.add_argument("--binary-from-stats", default="", dest="binary_from_stats",
                    help="with_stats CSV to compute per-arm binary lying from (overrides --fingerprints; "
                         "use for arm-based corpora, e.g. output/configs/llm_vs_llm_v2_persuasion_with_stats.csv)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
