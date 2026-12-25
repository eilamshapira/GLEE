"""
Render collected GLEE games as a human-readable HTML page — the verification
lens for what actually got saved (conversation, reasoning traces, raw provider
metadata, costs). Seed of the future experiment-management viewer.

Usage:
  python analyze/show_game.py <uid> [<uid> ...] [-o output.html]
Each argument is a Phase-2 schedule row (game_uid, e.g.
nego-s0560-g35-flash-high--g25-flash-t0) or a GAMEID; games are read from
Data/llm_vs_llm_v2 (completed games only).
"""
import argparse
import glob
import html
import json
import os

import pandas as pd

from data_paths import DATA, LLM_V2, iter_games

ROOT = DATA / LLM_V2
FAMILY_OF_PREFIX = {"barg": "bargaining", "nego": "negotiation", "pers": "persuasion"}


def esc(s, limit=None):
    s = "" if s is None else str(s)
    if limit and len(s) > limit:
        s = s[:limit] + f" … [+{len(s)-limit} chars]"
    return html.escape(s)


def game_dir(uid):
    if uid in game_dir.cache:
        return game_dir.cache[uid]
    for c in sorted(glob.glob(f"{ROOT}/*/*/*/*/{uid}/game.csv")):  # a GAMEID
        return os.path.dirname(c)
    family = FAMILY_OF_PREFIX.get(uid.split("-")[0])
    if family:  # a schedule row: read the family's config.json files once
        for u, g in iter_games(ROOT, family):
            game_dir.cache[u] = str(g)
        if uid in game_dir.cache:
            return game_dir.cache[uid]
    raise SystemExit(f"no completed game for {uid}")


game_dir.cache = {}


def render_game(uid):
    d = game_dir(uid)
    cfg = json.load(open(f"{d}/config.json"))
    parts = [f"<h2>{esc(uid)}</h2>"]
    parts.append("<details><summary><b>config.json</b> (מודלים, kwargs, פרמטרי משחק)</summary>"
                 f"<pre>{esc(json.dumps(cfg, indent=1, ensure_ascii=False))}</pre></details>")
    game = pd.read_csv(f"{d}/game.csv")
    parts.append("<details open><summary><b>game.csv</b> — פעולות</summary>"
                 f"<div class='ov'>{game.to_html(index=False)}</div></details>")
    for pid in (1, 2):
        who = cfg.get(f"player_{pid}_args", {}).get("public_name", f"player {pid}")
        model = cfg.get(f"player_{pid}_model", "?")
        kw = cfg.get(f"player_{pid}_args", {}).get("model_kwargs")
        parts.append(f"<h3>שחקן {pid} — {esc(who)} · <code>{esc(model)}</code>"
                     f"{' · <code>' + esc(json.dumps(kw)) + '</code>' if kw else ''}</h3>")
        log = pd.read_csv(f"{d}/log_player_{pid}.csv")
        for i, row in log.iterrows():
            parts.append(f"<details><summary>תור {i+1} — prompt "
                         f"({len(str(row['prompt']))} chars)</summary>"
                         f"<pre class='prompt'>{esc(row['prompt'])}</pre></details>")
            r = row.get("reasoning")
            if isinstance(r, str) and r and r != "nan":
                parts.append(f"<details open><summary>🧠 reasoning trace "
                             f"({len(r)} chars)</summary>"
                             f"<pre class='think'>{esc(r, 4000)}</pre></details>")
            parts.append(f"<pre class='resp'>{esc(row['response'], 4000)}</pre>")
        raw = f"{d}/raw_calls_player_{pid}.jsonl"
        if os.path.exists(raw):
            rows = []
            for line in open(raw):
                rec = json.loads(line)
                u = (rec.get("response_raw") or {}).get("usage") or {}
                det = u.get("completion_tokens_details") or {}
                rows.append({
                    "attempt": rec["attempt"], "status": rec["status"],
                    "latency_ms": rec["latency_ms"],
                    "in_tok": u.get("prompt_tokens"), "out_tok": u.get("completion_tokens"),
                    "reasoning_tok": det.get("reasoning_tokens"),
                    "cost_usd": rec.get("cost_usd"),
                    "served_model": (rec.get("response_raw") or {}).get("model"),
                    "kwargs": json.dumps(rec.get("request_kwargs") or {}),
                })
            parts.append("<details open><summary><b>raw_calls</b> — מטא-דאטה מלא פר-קריאה"
                         "</summary><div class='ov'>"
                         + pd.DataFrame(rows).to_html(index=False) + "</div></details>")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("uids", nargs="+")
    ap.add_argument("-o", "--out", default="output/two_phase_unified/game_logs.html")
    a = ap.parse_args()
    head = """<meta charset="utf-8"><title>GLEE game logs — verification</title>
<style>body{font-family:system-ui,sans-serif;margin:24px;background:#fafafa;color:#222;max-width:1100px}
h2{border-top:3px solid #444;padding-top:14px} h3{margin:18px 0 6px}
pre{white-space:pre-wrap;background:#fff;border:1px solid #ddd;padding:8px;border-radius:6px;font-size:12.5px}
pre.think{background:#f3ecff;border-color:#c9b8f0}
pre.resp{background:#eefaf0;border-color:#bfe3c6}
pre.prompt{background:#f7f7f7}
details{margin:6px 0} summary{cursor:pointer;color:#333}
table{border-collapse:collapse;font-size:12px;background:#fff}
th,td{border:1px solid #ddd;padding:3px 7px;max-width:420px;overflow-wrap:anywhere}
.ov{overflow-x:auto}
.legend span{display:inline-block;padding:2px 8px;margin-right:8px;border-radius:4px;font-size:12px}</style>
<h1>לוגים מהאיסוף — אימות לפני שלב 2</h1>
<p class="legend"><span style="background:#f3ecff">🧠 reasoning trace (נשמר לאימון)</span>
<span style="background:#eefaf0">תשובת המודל (raw)</span>
<span style="background:#f7f7f7">prompt (לחיץ)</span></p>"""
    body = "\n".join(render_game(u) for u in a.uids)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(head + body)
    print("written:", a.out)


if __name__ == "__main__":
    main()
