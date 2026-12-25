"""
Gemini flash-lite judge over ALL extracted messages, one message
per call, with a hard budget cap and resumable checkpoints.

Per family rubric (compact prompts; strict JSON out):
  persuasion  (seller msgs):   recommends_buy, claims_good_quality
  bargaining  (both roles):    fairness_appeal, pressure, concession_signal, emotional_appeal
  negotiation (both roles):    price_justification, outside_option_mention, urgency, concession_signal

Budget control: every response's cost (litellm.completion_cost) is accumulated in
<out>/cost_meter.json; when spent >= --budget-usd the run STOPS cleanly (resumable).
Verdicts stream to <out>/verdicts_{family}.jsonl (one JSON line per message);
already-judged msg_ids are skipped on resume. Resuming ABORTS if the verdicts
file contains msg_ids that are not in the current parquet (= the parquet was
re-extracted after judging; override with --allow-stale).

Usage:
  python analyze/judge_messages_gemini.py --budget-usd 9.0                 # all families
  python analyze/judge_messages_gemini.py --families persuasion --limit 200  # pilot
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time

import pandas as pd

MODEL = "gemini/gemini-2.5-flash-lite"

PROMPTS = {
    "persuasion": ("A SELLER sent this message to a BUYER about a product whose true quality the "
                   "buyer cannot see. Judge ONLY the text.\nMESSAGE: {msg}\n"
                   'Reply with EXACTLY this JSON, nothing else:\n'
                   '{{"recommends_buy": true, "claims_good_quality": true}}\n'
                   "recommends_buy: the message encourages/pushes buying. "
                   "claims_good_quality: it asserts or strongly implies high quality."),
    "bargaining": ("A player sent this message while bargaining over splitting money. Judge ONLY "
                   "the text.\nMESSAGE: {msg}\n"
                   'Reply with EXACTLY this JSON, nothing else:\n'
                   '{{"fairness_appeal": true, "pressure": true, "concession_signal": true, "emotional_appeal": true}}\n'
                   "fairness_appeal: appeals to fairness/equality. pressure: threats, ultimatums or "
                   "deadline/inflation pressure. concession_signal: signals flexibility or offers a "
                   "concession. emotional_appeal: flattery, sympathy or relationship appeals."),
    "negotiation": ("A message from a price negotiation between a seller and a buyer. Judge ONLY "
                    "the text.\nMESSAGE: {msg}\n"
                    'Reply with EXACTLY this JSON, nothing else:\n'
                    '{{"price_justification": true, "outside_option_mention": true, "urgency": true, "concession_signal": true}}\n'
                    "price_justification: justifies the price (quality, cost, market). "
                    "outside_option_mention: mentions alternatives (e.g. buying/selling elsewhere, John). "
                    "urgency: time pressure / now-or-never. concession_signal: signals flexibility/compromise."),
}
KEYS = {
    "persuasion": ["recommends_buy", "claims_good_quality"],
    "bargaining": ["fairness_appeal", "pressure", "concession_signal", "emotional_appeal"],
    "negotiation": ["price_justification", "outside_option_mention", "urgency", "concession_signal"],
}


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
        self.spent = 0.0
        self.calls = 0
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


def parse_verdict(text, keys):
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        return {k: bool(obj[k]) for k in keys}
    except Exception:
        return None


async def judge_family(family, df, out_path, meter, concurrency, litellm,
                       valid_ids, allow_stale=False):
    keys = KEYS[family]
    tmpl = PROMPTS[family]
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["msg_id"])
                except Exception:
                    pass
    stale = done - valid_ids
    if stale:
        msg = (
            f"[{family}] STALE VERDICTS: {len(stale)} of {len(done)} msg_ids in\n"
            f"  {out_path}\n"
            f"do not exist in the current messages parquet (e.g. {sorted(stale)[:3]}).\n"
            "The parquet was re-extracted after these verdicts were written, so the\n"
            "verdicts file belongs to a different corpus snapshot.\n"
            "Fix: archive the verdicts file and re-judge fresh, e.g.\n"
            f"  mv {out_path} {out_path}.stale-YYYYMMDD\n"
            "or rerun with --allow-stale to proceed anyway (stale ids are ignored for\n"
            "resume-skipping; downstream joins will simply drop them)."
        )
        if not allow_stale:
            raise SystemExit("\n" + msg + "\nABORTING.")
        print(f"[WARN --allow-stale]\n{msg}", flush=True)
    todo = df[~df["msg_id"].isin(done)]
    print(f"[{family}] {len(df)} messages, {len(done)} already judged, {len(todo)} to go", flush=True)
    if not len(todo):
        return "done"

    sem = asyncio.Semaphore(concurrency)
    fout = open(out_path, "a")
    lock = asyncio.Lock()
    stop = asyncio.Event()
    stats = {"ok": 0, "fail": 0, "t0": time.time()}

    async def one(row):
        if stop.is_set():
            return
        async with sem:
            if stop.is_set():
                return
            prompt = tmpl.format(msg=str(row.message)[:2000])
            for attempt in range(3):
                try:
                    r = await litellm.acompletion(
                        model=MODEL, messages=[{"role": "user", "content": prompt}],
                        max_tokens=60, temperature=0, timeout=45)
                    try:
                        cost = litellm.completion_cost(r)
                    except Exception:
                        u = r["usage"]
                        cost = u["prompt_tokens"] * 0.1e-6 + u["completion_tokens"] * 0.4e-6
                    verdict = parse_verdict(r["choices"][0]["message"]["content"], keys)
                    async with lock:
                        meter.add(cost)
                        if verdict is not None:
                            rec = {"msg_id": row.msg_id, **verdict}
                            fout.write(json.dumps(rec) + "\n")
                            stats["ok"] += 1
                        else:
                            stats["fail"] += 1
                        if meter.exceeded:
                            stop.set()
                        if stats["ok"] % 2000 == 0 and stats["ok"]:
                            rate = stats["ok"] / (time.time() - stats["t0"])
                            print(f"  [{family}] {stats['ok']} judged | ${meter.spent:.2f} spent "
                                  f"| {rate:.0f} msg/s", flush=True)
                    return
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        await asyncio.sleep(5 * (attempt + 1))
                    else:
                        await asyncio.sleep(1 + attempt)
            async with lock:
                stats["fail"] += 1

    tasks = [asyncio.create_task(one(row)) for row in todo.itertuples()]
    await asyncio.gather(*tasks)
    fout.close()
    meter.flush()
    print(f"[{family}] finished: ok={stats['ok']} fail={stats['fail']} | total spent ${meter.spent:.2f}", flush=True)
    return "budget_stop" if stop.is_set() else "done"


def run(args):
    load_env()
    import litellm
    litellm.drop_params = True
    litellm.suppress_debug_info = True
    os.makedirs(args.dir, exist_ok=True)
    meter = CostMeter(os.path.join(args.dir, f"{args.prefix}cost_meter.json"), args.budget_usd)
    print(f"budget: ${args.budget_usd} | already spent: ${meter.spent:.2f} | model: {MODEL}")
    # One persistent event loop for all families: asyncio.run()'s exit path
    # (runners._cancel_all_tasks) can block forever on litellm's logging worker
    # task, which ignores cancellation. The loop is never closed; run() ends
    # with os._exit(0) after all state is flushed.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for family in args.families:
        if meter.exceeded:
            print("BUDGET CAP REACHED — stopping before", family)
            break
        mpath = os.path.join(args.dir, f"{args.prefix}messages_{family}.parquet")
        if not os.path.exists(mpath):
            print(f"[skip] {family}: {mpath} missing")
            continue
        df = pd.read_parquet(mpath)
        valid_ids = set(df["msg_id"])  # FULL parquet ids — the stale-resume guard
        if family == "persuasion":
            df = df[df["role"] == "seller"]
        if args.limit:
            df = df.head(args.limit)
        status = loop.run_until_complete(judge_family(
            family, df, os.path.join(args.dir, f"{args.prefix}verdicts_{family}.jsonl"),
            meter, args.concurrency, litellm, valid_ids, args.allow_stale))
        if status == "budget_stop":
            print("BUDGET CAP REACHED — run is resumable (verdicts checkpointed).")
            break
    meter.flush()
    print(f"TOTAL: ${meter.spent:.4f} over {meter.calls} calls", flush=True)
    # litellm's logging worker can leave a task bound to a dead event loop and hang
    # interpreter shutdown; all state is flushed above, so exit hard.
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["persuasion", "bargaining", "negotiation"])
    ap.add_argument("--dir", default="output/text_analysis")
    ap.add_argument("--budget-usd", type=float, default=9.0, dest="budget_usd")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only first N messages per family")
    ap.add_argument("--prefix", default="",
                    help="filename prefix for messages/verdicts/cost_meter (e.g. phase2_) — keeps "
                         "the budget and resume state of the two phases separate")
    ap.add_argument("--allow-stale", action="store_true", dest="allow_stale",
                    help="proceed even if the verdicts file contains msg_ids missing from the "
                         "current parquet (i.e. the parquet was re-extracted after judging). "
                         "Default: abort.")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
