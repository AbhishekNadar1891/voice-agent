"""Text-only call in the terminal: the quickest way to try the agent without a mic.

    python -m voice_agent.chat                 # Ollama (qwen2.5:7b)
    python -m voice_agent.chat --provider rules  # no model at all
"""
from __future__ import annotations

import argparse
import json

from .agent import Agent
from .llm import make_llm


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default=None, help="ollama | openai_compatible | rules")
    p.add_argument("--show-tools", action="store_true")
    args = p.parse_args()
    agent = Agent(make_llm(args.provider))
    print("BOT:", agent.greeting())
    while True:
        try:
            user = input("YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        print("BOT: ", end="", flush=True)
        for delta in agent.respond(user):
            print(delta, end="", flush=True)
        print()
        if args.show_tools:
            for c in agent.turns[-1].tool_calls:
                print("   tool:", c["name"], json.dumps(c["arguments"], ensure_ascii=False), "->",
                      json.dumps(c["result"], ensure_ascii=False)[:160])
        if agent.order.confirmed:
            print("[order placed]", json.dumps(agent.order.summary(), ensure_ascii=False))
            break


if __name__ == "__main__":
    main()
