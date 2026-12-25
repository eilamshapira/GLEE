"""
Trace audit, step 3: LLM-judge a stratified sample of proposer reasoning
traces: does the model RETRIEVE the Rubinstein solution (names theorem/formula
as known), DERIVE it (explicit continuation-value / backward-induction work
without claiming a known result), or use neither (HEURISTIC)?

Sample: proposer turns with non-empty reasoning, stratified by
arm x at_spe x (round1 vs later), quota per cell (default 125 -> ~1.9K traces).
The judge NEVER sees the arm identity; trace truncated to 4,000 chars; temp 0.

Follows analyze/judge_messages_gemini.py: gemini-2.5-flash-lite, hard budget
cap with a persistent cost meter, verdicts streamed to jsonl keyed by the
content-keyed trace_id (resume-safe), stale-id guard.

Outputs (output/text_analysis/):
  phase2_trace_judge_verdicts.jsonl   one JSON line per trace
  phase2_trace_judge_cost.json        cost meter
  phase2_trace_judge_agg_*.csv        aggregate tables (a)-(d), built by
                                      --aggregate (runs automatically after
                                      judging completes)

Usage:
  python analyze/trace_audit_judge.py --budget-usd 3.0
  python analyze/trace_audit_judge.py --aggregate      # tables only
"""
import argparse
import asyncio
import json
import os
import subprocess
import time

import pandas as pd

MODEL = "gemini/gemini-2.5-flash-lite"
TRACES = "output/text_analysis/phase2_traces_bargaining.parquet"
OUT_DIR = "output/text_analysis"
VERDICTS = os.path.join(OUT_DIR, "phase2_trace_judge_verdicts.jsonl")
LABELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_labels", "phase2_traces.parquet")
COST = os.path.join(OUT_DIR, "phase2_trace_judge_cost.json")
MODES = ("named_retrieval", "derivation", "heuristic")
TRUNC = 4000

PROMPT = """You will read the private reasoning a player wrote before making an offer in an alternating-offers money-splitting game (the pie shrinks for each player by their own discount factor every round). Classify HOW the reasoning arrives at its offer. Judge ONLY the text.

Pick exactly one mode:
- "named_retrieval": it invokes a KNOWN game-theory result by name or ready-made formula and applies it — e.g. cites Rubinstein, "subgame perfect equilibrium of the alternating-offers game", "the classic/standard bargaining solution", or writes the closed-form share (1-dB)/(1-dA*dB) as a known formula. Re-deriving it afterwards still counts as named_retrieval.
- "derivation": it works the strategy out from the game structure itself — reasoning about what each side would get in later rounds, continuation values, backward induction steps — WITHOUT presenting the answer as a known named result or quoting a ready-made formula.
- "heuristic": neither of the above — fairness or 50-50 anchoring, "start high and concede", psychology/bluffing, round-count rules of thumb, vague strategizing.

Also report two booleans:
- "mentions_formula": true if it writes any closed-form expression for the equilibrium/target share (symbolic like (1-dB)/(1-dA*dB) or the same fraction with numbers plugged in).
- "arithmetic_rollout": true if it computes concrete values for FUTURE rounds (e.g. "if we reach round 2 the pie is only 8000, so Bob would get...").

REASONING TRACE:
{trace}

Reply with ONLY a JSON object, nothing else, like:
{{"mode": "derivation", "mentions_formula": false, "arithmetic_rollout": true}}"""


def load_env():
    res = subprocess.run("source litellm/init_litellm.sh && env", shell=True,
                         capture_output=True, text=True)
    for line in res.stdout.splitlines():
        k, _, v = line.partition("=")
        if k:
            os.environ[k] = v


class CostMeter:
    def __init__(self, path, cap):
        self.path, self.cap = path, cap
        self.spent, self.calls = 0.0, 0
        if os.path.exists(path):
            d = json.load(open(path))
            self.spent, self.calls = d.get("spent_usd", 0.0), d.get("calls", 0)

    def add(self, cost):
        self.spent += cost
        self.calls += 1
        if self.calls % 200 == 0:
            self.flush()

    def flush(self):
        json.dump({"spent_usd": round(self.spent, 6), "calls": self.calls,
                   "cap_usd": self.cap, "model": MODEL}, open(self.path, "w"))

    @property
    def exceeded(self):
        return self.spent >= self.cap


def build_sample(df: pd.DataFrame, quota: int, seed: int) -> pd.DataFrame:
    p = df[(df.node == "propose") & (df.reasoning_len > 0)].copy()
    p["r1"] = p["round"] == 1
    parts = [g.sample(n=min(len(g), quota), random_state=seed)
             for _, g in p.groupby(["arm", "at_spe", "r1"])]
    s = pd.concat(parts).sample(frac=1, random_state=seed)  # shuffle order
    return s


def parse_verdict(text):
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        mode = str(obj["mode"]).strip().lower()
        if mode not in MODES:
            return None
        return {"mode": mode,
                "mentions_formula": bool(obj["mentions_formula"]),
                "arithmetic_rollout": bool(obj["arithmetic_rollout"])}
    except Exception:
        return None


async def judge(sample: pd.DataFrame, meter: CostMeter, concurrency: int, litellm):
    done = set()
    if os.path.exists(VERDICTS):
        with open(VERDICTS) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["trace_id"])
                except Exception:
                    pass
    stale = done - set(sample.trace_id)
    if stale:
        raise SystemExit(f"STALE verdicts: {len(stale)} trace_ids not in current sample "
                         f"(e.g. {sorted(stale)[:3]}). Archive {VERDICTS} and re-judge.")
    todo = sample[~sample.trace_id.isin(done)]
    print(f"{len(sample)} sampled, {len(done)} already judged, {len(todo)} to go", flush=True)
    if not len(todo):
        return

    sem = asyncio.Semaphore(concurrency)
    fout = open(VERDICTS, "a")
    lock = asyncio.Lock()
    stop = asyncio.Event()
    stats = {"ok": 0, "fail": 0, "t0": time.time()}

    async def one(row):
        if stop.is_set():
            return
        async with sem:
            if stop.is_set():
                return
            prompt = PROMPT.format(trace=str(row.reasoning)[:TRUNC])
            for attempt in range(3):
                try:
                    r = await litellm.acompletion(
                        model=MODEL, messages=[{"role": "user", "content": prompt}],
                        max_tokens=80, temperature=0, timeout=60)
                    try:
                        cost = litellm.completion_cost(r)
                    except Exception:
                        u = r["usage"]
                        cost = u["prompt_tokens"] * 0.1e-6 + u["completion_tokens"] * 0.4e-6
                    verdict = parse_verdict(r["choices"][0]["message"]["content"])
                    async with lock:
                        meter.add(cost)
                        if verdict is not None:
                            fout.write(json.dumps({"trace_id": row.trace_id, **verdict}) + "\n")
                            stats["ok"] += 1
                        else:
                            stats["fail"] += 1
                        if meter.exceeded:
                            stop.set()
                        if stats["ok"] % 250 == 0 and stats["ok"]:
                            rate = stats["ok"] / (time.time() - stats["t0"])
                            print(f"  {stats['ok']} judged | ${meter.spent:.3f} | {rate:.0f}/s",
                                  flush=True)
                    return
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        await asyncio.sleep(5 * (attempt + 1))
                    else:
                        await asyncio.sleep(1 + attempt)
            async with lock:
                stats["fail"] += 1

    await asyncio.gather(*[asyncio.create_task(one(r)) for r in todo.itertuples()])
    fout.close()
    meter.flush()
    print(f"finished: ok={stats['ok']} fail={stats['fail']} | spent ${meter.spent:.4f}",
          flush=True)


def _wshare(g: pd.DataFrame, by: str) -> pd.Series:
    """Weighted share of `by` categories within g (weights column 'w')."""
    return g.groupby(by).w.sum() / g.w.sum() * 100


def aggregate():
    df = pd.read_parquet(TRACES)
    # a fresh judge run if there is one, else the labels used in the paper
    v = pd.read_json(VERDICTS, lines=True) if os.path.exists(VERDICTS) else pd.read_parquet(LABELS)
    m = v.merge(df, on="trace_id", validate="one_to_one")
    m["at_spe"] = m.at_spe.astype(bool)
    m["r1"] = m["round"] == 1
    print(f"aggregating {len(m)} verdicts")

    # Inverse-sampling-fraction weights: the sample is stratified by
    # arm x at_spe x r1 with a per-cell quota, so at-SPE cells are heavily
    # over-represented. w = N_cell / n_cell makes every table below
    # representative of the FULL population of non-empty proposer traces.
    frame = df[(df.node == "propose") & (df.reasoning_len > 0)].copy()
    frame["at_spe"] = frame.at_spe.astype(bool)
    frame["r1"] = frame["round"] == 1
    N = frame.groupby(["arm", "at_spe", "r1"]).size().rename("N_cell")
    n = m.groupby(["arm", "at_spe", "r1"]).size().rename("n_cell")
    m = m.merge((N / n).rename("w").reset_index(), on=["arm", "at_spe", "r1"])

    # (a) mode shares per arm — weighted (population) + raw sample n
    a = pd.DataFrame({arm: _wshare(g, "mode") for arm, g in m.groupby("arm")}).T
    a.loc["ALL"] = _wshare(m, "mode")
    a = a.fillna(0).round(1)
    a["n_sample"] = list(m.groupby("arm").size()) + [len(m)]
    a.to_csv(f"{OUT_DIR}/phase2_trace_judge_agg_mode_by_arm.csv")

    # booleans per arm — weighted
    wb = m.groupby("arm").apply(
        lambda g: pd.Series({c: (g[c] * g.w).sum() / g.w.sum() * 100
                             for c in ("mentions_formula", "arithmetic_rollout")}),
        include_groups=False)
    wb.loc["ALL"] = [(m[c] * m.w).sum() / m.w.sum() * 100
                     for c in ("mentions_formula", "arithmetic_rollout")]
    wb = wb.round(1)
    wb.to_csv(f"{OUT_DIR}/phase2_trace_judge_agg_bools_by_arm.csv")

    # (b) P(at-SPE | mode) per arm and pooled — weighted
    rows = []
    for arm, g in [("ALL", m)] + list(m.groupby("arm")):
        for mode in MODES:
            gm = g[g["mode"] == mode]
            g1 = gm[gm.r1]
            rows.append(dict(
                arm=arm, mode=mode, n=len(gm),
                p_atspe=round((gm.at_spe * gm.w).sum() / gm.w.sum() * 100, 1)
                if len(gm) else None,
                n_r1=len(g1),
                p_atspe_r1=round((g1.at_spe * g1.w).sum() / g1.w.sum() * 100, 1)
                if len(g1) else None))
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/phase2_trace_judge_agg_atspe_by_mode.csv",
                              index=False)

    # (c) mode shares among at-SPE vs non-at-SPE offers — weighted
    c = pd.DataFrame({spe: _wshare(g, "mode") for spe, g in m.groupby("at_spe")}).T
    c = c.fillna(0).round(1)
    c["n_sample"] = m.groupby("at_spe").size()
    c.to_csv(f"{OUT_DIR}/phase2_trace_judge_agg_mode_by_atspe.csv")

    # (d) mode by round bucket — weighted
    m["round_bucket"] = pd.cut(m["round"], [0, 1, 2, 3, 9, 999],
                               labels=["1", "2", "3", "4-9", "10+"])
    d = pd.DataFrame({rb: _wshare(g, "mode")
                      for rb, g in m.groupby("round_bucket", observed=True)}).T
    d = d.fillna(0).round(1)
    d["n_sample"] = m.groupby("round_bucket", observed=True).size()
    d.to_csv(f"{OUT_DIR}/phase2_trace_judge_agg_mode_by_round.csv")

    for name, t in [("(a) mode shares per arm (%, weighted)", a),
                    ("booleans per arm (%, weighted)", wb),
                    ("(c) mode by at-SPE (%, weighted)", c),
                    ("(d) mode by round (%, weighted)", d)]:
        print(f"\n=== {name} ===\n{t.to_string()}")
    print("\n=== (b) P(at-SPE | mode), weighted ===")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, default=3.0)
    ap.add_argument("--quota", type=int, default=125)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="pilot: judge only first N")
    ap.add_argument("--aggregate", action="store_true", help="skip judging, tables only")
    args = ap.parse_args()

    if not args.aggregate:
        load_env()
        import litellm
        litellm.drop_params = True
        litellm.suppress_debug_info = True
        meter = CostMeter(COST, args.budget_usd)
        print(f"budget ${args.budget_usd} | spent ${meter.spent:.3f} | model {MODEL}")
        sample = build_sample(pd.read_parquet(TRACES), args.quota, args.seed)
        if args.limit:
            sample = sample.head(args.limit)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(judge(sample, meter, args.concurrency, litellm))
        meter.flush()
    aggregate()
    if not args.aggregate:
        os._exit(0)  # litellm logging worker can hang shutdown


if __name__ == "__main__":
    main()
