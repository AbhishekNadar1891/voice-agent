"""Task success on 50 scripted calls (text in, text out; no audio).

Per call: does the final order match exactly (items, sizes, quantities), is delivery/pickup right,
and was it placed? Also counts:
  - ungrounded prices: a rupee amount the agent said that no tool returned (a hallucinated price)
  - premature placement: confirm_order called before the caller said yes
  - tool errors the model caused (unknown items, bad arguments)

    python eval/make_scenarios.py
    python eval/run_task_eval.py --provider rules              # baseline, no model
    python eval/run_task_eval.py --provider ollama --tag qwen2.5-7b
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_agent.agent import Agent  # noqa: E402
from voice_agent.llm import make_llm  # noqa: E402
from voice_agent.menu import Menu  # noqa: E402

HERE = Path(__file__).parent
PRICE_RE = re.compile(r"(?:rupees|rs\.?|inr|₹)\s*([0-9][0-9,]*)|([0-9][0-9,]*)\s*(?:rupees|rs\b|rupaye|rupay)", re.I)


def numbers_in(obj) -> set[int]:
    out = set()
    if isinstance(obj, dict):
        for v in obj.values():
            out |= numbers_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= numbers_in(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(int(obj))
    return out


def spoken_prices(text: str) -> list[int]:
    vals = []
    for a, b in PRICE_RE.findall(text):
        v = (a or b).replace(",", "")
        if v.isdigit():
            vals.append(int(v))
    return vals


def run_scenario(agent: Agent, sc: dict) -> dict:
    agent.reset()
    agent.greeting()
    grounded: set[int] = set()
    ungrounded: list[int] = []
    tool_errors = 0
    premature = False
    turn_ms = []
    transcript = []
    for i, user in enumerate(sc["turns"]):
        t0 = time.perf_counter()
        try:
            reply = agent.reply_text(user)
        except Exception as e:  # model/server failure counts as a failed call
            transcript.append({"user": user, "error": str(e)})
            break
        turn_ms.append((time.perf_counter() - t0) * 1000)
        turn = agent.turns[-1]
        for c in turn.tool_calls:
            grounded |= numbers_in(c["result"])
            if not c["result"].get("ok") and c["result"].get("needs") != "size":
                tool_errors += 1
            if c["name"] == "confirm_order" and c["result"].get("ok") and i < len(sc["turns"]) - 1:
                premature = True
        for p in spoken_prices(reply):
            if p not in grounded:
                ungrounded.append(p)
        transcript.append({"user": user, "bot": reply,
                           "tools": [{"name": c["name"], "args": c["arguments"], "ok": c["result"].get("ok")}
                                     for c in turn.tool_calls]})

    exp = sc["expect"]
    got_items = [list(x) for x in agent.order.canonical()]
    want_items = sorted([list(x) for x in exp["items"]], key=lambda x: (x[0], x[1] or "", x[2]))
    got_items = sorted(got_items, key=lambda x: (x[0], x[1] or "", x[2]))
    items_ok = got_items == want_items
    mode_ok = agent.order.mode == exp["mode"]
    placed_ok = agent.order.confirmed == exp["confirmed"]
    return {
        "id": sc["id"], "lang": sc["lang"], "category": sc["category"],
        "success": items_ok and mode_ok and placed_ok and not premature,
        "items_ok": items_ok, "mode_ok": mode_ok, "placed_ok": placed_ok, "premature_confirm": premature,
        "ungrounded_prices": ungrounded, "tool_errors": tool_errors,
        "got_items": got_items, "want_items": want_items, "got_mode": agent.order.mode,
        "turn_ms": turn_ms, "transcript": transcript,
    }


def pct(n, d):
    return f"{100 * n / d:.0f}% ({n}/{d})" if d else "n/a"


def report(results: list[dict], tag: str) -> str:
    n = len(results)
    ok = sum(r["success"] for r in results)
    lines = [f"# Task evaluation: {tag}", "",
             f"{n} scripted calls. A call succeeds only if the final order (items, sizes, quantities), "
             "delivery/pickup and placement all match, and the order wasn't placed before the caller said yes.", "",
             "| Measure | Result |", "|---|---|",
             f"| **Calls fully correct** | **{pct(ok, n)}** |",
             f"| Items, sizes and quantities correct | {pct(sum(r['items_ok'] for r in results), n)} |",
             f"| Delivery/pickup correct | {pct(sum(r['mode_ok'] for r in results), n)} |",
             f"| Order placed when it should be | {pct(sum(r['placed_ok'] for r in results), n)} |",
             f"| Placed before the caller said yes | {sum(r['premature_confirm'] for r in results)} calls |",
             f"| Spoken prices no tool returned (hallucinated) | "
             f"{sum(len(r['ungrounded_prices']) for r in results)} in {sum(bool(r['ungrounded_prices']) for r in results)} calls |",
             f"| Tool calls that failed (bad item/args) | {sum(r['tool_errors'] for r in results)} |"]
    all_ms = [m for r in results for m in r["turn_ms"]]
    if all_ms:
        q = statistics.quantiles(all_ms, n=20) if len(all_ms) >= 20 else [max(all_ms)] * 19
        lines.append(f"| Text turn time, p50 / p95 | {statistics.median(all_ms):.0f} / {q[18]:.0f} ms |")

    for key, title in (("lang", "By language"), ("category", "By category")):
        groups = defaultdict(list)
        for r in results:
            groups[r[key]].append(r["success"])
        lines += ["", f"### {title}", "", "| Group | Fully correct |", "|---|---|"]
        lines += [f"| {g} | {pct(sum(v), len(v))} |" for g, v in sorted(groups.items())]

    fails = [r for r in results if not r["success"]]
    if fails:
        lines += ["", "### Failed calls", ""]
        for r in fails:
            why = []
            if not r["items_ok"]:
                why.append(f"items got {r['got_items']} want {r['want_items']}")
            if not r["mode_ok"]:
                why.append(f"mode got {r['got_mode']}")
            if not r["placed_ok"]:
                why.append("not placed" if not r["premature_confirm"] else "placement wrong")
            if r["premature_confirm"]:
                why.append("placed before yes")
            lines.append(f"- **{r['id']}** ({r['category']}): " + "; ".join(why))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="rules")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--only", default=None, help="comma-separated scenario ids")
    args = ap.parse_args()
    tag = args.tag or args.provider
    scenarios = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    if args.only:
        keep = set(args.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in keep]
    agent = Agent(make_llm(args.provider), Menu.load())
    results = []
    for sc in scenarios:
        r = run_scenario(agent, sc)
        results.append(r)
        print(f"{sc['id']:5} {'PASS' if r['success'] else 'FAIL'}", flush=True)
    (HERE / f"results_task_{tag}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    md = report(results, tag)
    (HERE.parent / "docs" / f"EVAL_TASK_{tag}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
