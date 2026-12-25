"""Validate the message judge without human annotators.

The textual findings rest on labels produced by one LLM judge. Agreement among
judges alone would only show reliability — several models can share a bias and
be wrong together — so this script pairs it with a criterion that does not come
from any model:

1. **Cross-provider agreement.** The same messages, the same prompts, judged by
   models from three different providers. Reports pairwise agreement, Cohen's
   kappa, and how often the production judge matches the majority of the panel.

2. **Predictive validity against recorded behavior.** Each rubric item that has
   an objective counterpart in the game log is tested against it, so the label
   has to predict something the judge never saw:
   - persuasion ``claims_good_quality`` against the round's true quality, which
     the seller knows and the judge does not, and against the buyer's purchase;
   - bargaining and negotiation ``concession_signal`` against whether the
     speaker's *next* offer actually conceded.

Usage (from the repo root):
    python analyze/judge_validation.py --prefix phase2_ --per-family 200
    python analyze/judge_validation.py --panel-only          # skip criterion part
    python analyze/judge_validation.py --criterion-only --prefix phase2_   # no API calls

Outputs: output/judge_validation/{panel_agreement,criterion_validity,panel_labels}.csv
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analyze"))
from judge_messages_gemini import KEYS, MODEL, PROMPTS, load_env, parse_verdict  # noqa: E402
from data_paths import game_dir  # noqa: E402
from text_corpus_aggregate import labels_path, load_verdicts  # noqa: E402

# One judge per model lineage; the production judge is MODEL (Google DeepMind).
PANEL = {"production": MODEL,
         "anthropic": "anthropic/claude-haiku-4-5-20251001",
         "llama": "vertex_ai/meta/llama-3.3-70b-instruct-maas"}
# The Vertex MaaS endpoint serving Llama is tightly rate limited; without its own
# concurrency cap it stalls the whole panel behind 429s.
CONCURRENCY = {"production": 16, "anthropic": 8, "llama": 2}
TA = REPO_ROOT / "output" / "text_analysis"
OUT = REPO_ROOT / "output" / "judge_validation"


def stratified_sample(df, family, n, seed):
    """Sample messages spread over speakers and over the production labels."""
    rng = np.random.default_rng(seed)
    strata = ["model"] + (["ctx_quality"] if family == "persuasion" else ["role"])
    strata = [c for c in strata if c in df.columns]
    if not strata:
        return df.sample(min(n, len(df)), random_state=seed)
    groups = list(df.groupby(strata))
    per = max(1, n // max(1, len(groups)))
    picks = [g.sample(min(per, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in groups]
    out = pd.concat(picks)
    return out.sample(min(n, len(out)), random_state=seed)


async def judge_panel(family, messages, litellm):
    """Return {judge_name: {msg_id: {key: bool}}} for every judge in PANEL."""
    keys, tmpl = KEYS[family], PROMPTS[family]
    out = {name: {} for name in PANEL}
    sems = {name: asyncio.Semaphore(CONCURRENCY[name]) for name in PANEL}

    async def one(name, model, msg_id, text):
        async with sems[name]:
            delay = 2.0
            for _ in range(4):
                try:
                    r = await asyncio.wait_for(litellm.acompletion(
                        model=model, messages=[{"role": "user", "content": tmpl.format(msg=text)}],
                        temperature=0, max_tokens=100, num_retries=0), timeout=60)
                    v = parse_verdict(r.choices[0].message.content or "", keys)
                    if v:
                        out[name][msg_id] = v
                        return
                except Exception:  # noqa: BLE001 - back off, then give up on this message
                    await asyncio.sleep(delay)
                    delay *= 2

    await asyncio.gather(*[one(name, model, r.msg_id, r.message)
                           for name, model in PANEL.items()
                           for r in messages.itertuples()])
    return out


def agreement_table(family, panel, sample):
    rows = []
    names = list(PANEL)
    common = set.intersection(*[set(panel[n]) for n in names])
    for key in KEYS[family]:
        lab = {n: pd.Series({m: panel[n][m][key] for m in common}) for n in names}
        maj = (sum(lab[n].astype(int) for n in names) >= 2)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                agree = (lab[a] == lab[b]).mean()
                po, pa, pb = agree, lab[a].mean(), lab[b].mean()
                pe = pa * pb + (1 - pa) * (1 - pb)
                rows.append(dict(family=family, item=key, pair=f"{a}|{b}", n=len(common),
                                 agreement=po, kappa=(po - pe) / (1 - pe) if pe < 1 else np.nan,
                                 rate_a=pa, rate_b=pb))
        rows.append(dict(family=family, item=key, pair="production|majority", n=len(common),
                         agreement=(lab["production"] == maj).mean(), kappa=np.nan,
                         rate_a=lab["production"].mean(), rate_b=maj.mean()))
    return rows


def _game_csv(family, game_id, root, game_uid=None):
    """game.csv of one game, in the classic or the per-schedule-row layout."""
    uid = game_uid if isinstance(game_uid, str) else None
    path = os.path.join(game_dir(root, family, game_id, uid), "game.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def criterion_validity(prefix, root, limit_games=400):
    """Test labels against facts recorded in the game logs, which no judge saw."""
    rows = []

    # Persuasion: the seller knows the product's true quality, the judge does not.
    # A label that tracks quality is reading the message for content, not for tone.
    mp, vp = TA / f"{prefix}messages_persuasion.parquet", Path(labels_path(str(TA), prefix, "persuasion"))
    if mp.exists() and vp.exists():
        d = pd.read_parquet(mp).merge(
            load_verdicts(str(vp)), on="msg_id")
        d = d[d.ctx_quality.isin(["low", "high"])]
        hi = d[d.ctx_quality == "high"].claims_good_quality.mean()
        lo = d[d.ctx_quality == "low"].claims_good_quality.mean()
        rows.append(dict(family="persuasion", label="claims_good_quality",
                         criterion="the product really is high quality", n=len(d),
                         rate_if_true=hi, rate_if_false=lo, lift=hi - lo))
        bought = d.ctx_decision.astype(str).str.lower().eq("yes")
        rows.append(dict(family="persuasion", label="recommends_buy",
                         criterion="the buyer bought this round", n=len(d),
                         rate_if_true=d.loc[bought, "recommends_buy"].mean(),
                         rate_if_false=d.loc[~bought, "recommends_buy"].mean(),
                         lift=d.loc[bought, "recommends_buy"].mean()
                         - d.loc[~bought, "recommends_buy"].mean()))

    # Bargaining and negotiation: does a concession signal precede a real concession,
    # i.e. does the speaker's next offer actually move toward the opponent?
    price = {"bargaining": "alice_gain", "negotiation": "product_price"}
    for family, col in price.items():
        mf, vf = TA / f"{prefix}messages_{family}.parquet", Path(labels_path(str(TA), prefix, family))
        if not (mf.exists() and vf.exists()):
            continue
        d = pd.read_parquet(mf).merge(
            load_verdicts(str(vf)), on="msg_id")
        recs = []
        for gid, g in list(d.groupby("game_id"))[:limit_games]:
            uid = g["game_uid"].iloc[0] if "game_uid" in g.columns else None
            raw = _game_csv(family, gid, root, uid)
            if raw is None or col not in raw.columns:
                continue
            offers = raw.dropna(subset=[col])[["player", "round", col]]
            for r in g.itertuples():
                own = offers[offers.player == r.player_name].sort_values("round")
                cur = own[own["round"] == r.round]
                nxt = own[own["round"] > r.round]
                if cur.empty or nxt.empty:
                    continue
                delta = float(nxt.iloc[0][col]) - float(cur.iloc[0][col])
                # Alice concedes by asking less; Bob (negotiation buyer) by offering more.
                conceded = delta < 0 if r.player_name == "Alice" else delta > 0
                recs.append((bool(r.concession_signal), conceded))
        if recs:
            sig = pd.DataFrame(recs, columns=["signal", "conceded"])
            rows.append(dict(family=family, label="concession_signal",
                             criterion="the speaker's next offer really concedes",
                             n=len(sig),
                             rate_if_true=sig[sig.conceded].signal.mean(),
                             rate_if_false=sig[~sig.conceded].signal.mean(),
                             lift=sig[sig.conceded].signal.mean()
                             - sig[~sig.conceded].signal.mean()))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="phase2_", help="message/verdict file prefix")
    ap.add_argument("--per-family", type=int, default=200, dest="per_family")
    ap.add_argument("--seed", type=int, default=20260816)
    ap.add_argument("--panel-only", action="store_true", dest="panel_only")
    ap.add_argument("--criterion-only", action="store_true", dest="criterion_only")
    ap.add_argument("--data-root", default="Data/llm_vs_llm_v2", dest="data_root",
                    help="raw data root for the criterion checks (either layout)")
    args = ap.parse_args()

    if args.criterion_only:
        OUT.mkdir(parents=True, exist_ok=True)
        crit = pd.DataFrame(criterion_validity(args.prefix, args.data_root))
        crit.to_csv(OUT / "criterion_validity.csv", index=False)
        print(crit.round(3).to_string(index=False))
        return

    load_env()
    import litellm
    litellm.drop_params = True
    litellm.suppress_debug_info = True
    OUT.mkdir(parents=True, exist_ok=True)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    agree_rows, label_rows = [], []
    for family in ["persuasion", "bargaining", "negotiation"]:
        path = TA / f"{args.prefix}messages_{family}.parquet"
        if not path.exists():
            print(f"[skip] {path} missing")
            continue
        df = pd.read_parquet(path)
        if family == "persuasion":
            df = df[df.role == "seller"]
        sample = stratified_sample(df, family, args.per_family, args.seed)
        print(f"[{family}] judging {len(sample)} messages with {len(PANEL)} judges", flush=True)
        panel = loop.run_until_complete(judge_panel(family, sample, litellm))
        for name in PANEL:
            print(f"    {name:11s} labelled {len(panel[name])}/{len(sample)}")
        agree_rows += agreement_table(family, panel, sample)
        for name, labels in panel.items():
            for msg_id, verdict in labels.items():
                label_rows.append(dict(family=family, judge=name, msg_id=msg_id, **verdict))

    pd.DataFrame(agree_rows).to_csv(OUT / "panel_agreement.csv", index=False)
    pd.DataFrame(label_rows).to_csv(OUT / "panel_labels.csv", index=False)
    print("\n=== cross-provider agreement ===")
    a = pd.DataFrame(agree_rows)
    print(a[a.pair != "production|majority"].groupby(["family", "item"])
          [["agreement", "kappa"]].mean().round(3).to_string())
    print("\nproduction judge vs panel majority:")
    print(a[a.pair == "production|majority"][["family", "item", "agreement"]]
          .round(3).to_string(index=False))

    if not args.panel_only:
        crit = pd.DataFrame(criterion_validity(args.prefix, args.data_root))
        crit.to_csv(OUT / "criterion_validity.csv", index=False)
        print("\n=== predictive validity against recorded behavior ===")
        print(crit.round(3).to_string(index=False))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
