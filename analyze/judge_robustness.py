"""Checks on the message judge that need no second model family (Appendix D).

  weighting    false-quality-claim rate per Phase-2 arm, weighting messages equally
               vs games equally (from the released labels, no API calls)
  repeat       self-consistency: judge a stratified sample again with the same prompt
               and compare with the labels used in the paper (needs GEMINI_API_KEY)
  flip         prompt wording: the same sample with the true/false values of the example
               reply in the prompt inverted, and the resulting shift in each rate

Agreement with other judges and with recorded behavior is in judge_validation.py.

Run first: python analyze/phase2_extract_messages.py
Usage:     python analyze/judge_robustness.py [--repeat 150] [--flip 150]
Outputs:   output/judge_robustness/{weighting,repeat,flip}.csv
"""
import argparse
import asyncio
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from judge_messages_gemini import KEYS, MODEL, PROMPTS, parse_verdict  # noqa: E402
from text_corpus_aggregate import TAGS, labels_path, load_verdicts  # noqa: E402

TEXT = "output/text_analysis"
OUT = "output/judge_robustness"


def labelled(family):
    m = pd.read_parquet(f"{TEXT}/phase2_messages_{family}.parquet")
    return m.merge(load_verdicts(labels_path(TEXT, "phase2_", family)), on="msg_id", validate="one_to_one")


def weighting():
    d = labelled("persuasion")
    d = d[d.ctx_quality == "low"].assign(y=lambda x: x.claims_good_quality.astype(float))
    t = pd.DataFrame({"by_message": d.groupby("alice_arm").y.mean(),
                      "by_game": d.groupby(["alice_arm", "game_id"]).y.mean().groupby("alice_arm").mean()})
    t["difference"] = t.by_game - t.by_message
    return t.sort_values("by_message", ascending=False)


async def judge(template, keys, messages, workers=16):
    """{msg_id: {tag: bool}} from the production judge under the given prompt."""
    import litellm

    out, gate = {}, asyncio.Semaphore(workers)

    async def one(msg_id, text):
        async with gate:
            for wait in (2, 4, 8, 16):
                try:
                    r = await litellm.acompletion(model=MODEL, temperature=0, max_tokens=100, timeout=60,
                                                  messages=[{"role": "user", "content": template.format(msg=text)}])
                    v = parse_verdict(r.choices[0].message.content or "", keys)
                    if v:
                        out[msg_id] = v
                        return
                except Exception:  # noqa: BLE001 - back off, then give up on this message
                    await asyncio.sleep(wait)

    await asyncio.gather(*[one(r.msg_id, r.message) for r in messages.itertuples()])
    return out


def flip_example(template):
    """Invert the true/false values of the example reply at the end of the prompt."""
    head, sep, example = template.rpartition("{{")
    return head + sep + re.sub("true|false", lambda m: "false" if m[0] == "true" else "true", example)


def rejudge(n, flip, seed=0):
    from sklearn.metrics import cohen_kappa_score

    rows = []
    for family in TAGS:
        d = labelled(family)
        s = d.groupby("alice_arm", group_keys=False).sample(max(1, n // d.alice_arm.nunique()), random_state=seed)
        template = flip_example(PROMPTS[family]) if flip else PROMPTS[family]
        again = asyncio.run(judge(template, KEYS[family], s))
        s = s[s.msg_id.isin(again)]
        for tag in KEYS[family]:
            a, b = s[tag].astype(bool), s.msg_id.map(lambda i: bool(again[i][tag]))
            rows.append(dict(family=family, item=tag, n=len(s), rate_paper=a.mean(), rate_again=b.mean(),
                             shift_pp=100 * (b.mean() - a.mean()), agreement=(a == b).mean(),
                             kappa=cohen_kappa_score(a, b) if a.nunique() > 1 else float("nan")))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat", type=int, default=0, help="messages per family to judge again (API calls)")
    ap.add_argument("--flip", type=int, default=0, help="as --repeat, with the prompt's example reply inverted")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    w = weighting()
    w.to_csv(f"{OUT}/weighting.csv")
    print(w.round(3).to_string(), "\nlargest difference:", round(w.difference.abs().max(), 3))
    for name, n in (("repeat", a.repeat), ("flip", a.flip)):
        if n:
            r = rejudge(n, flip=name == "flip")
            r.to_csv(f"{OUT}/{name}.csv", index=False)
            print(f"\n{name}\n", r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
