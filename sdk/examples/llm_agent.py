"""Example LLM-powered agent using ``glee_sdk.agents.LLMPlayer``.

Works with any provider supported by LiteLLM, either offline via ``LocalClient``
or live on the GLEE Competition platform via ``GleeClient``.

Usage:
    pip install "glee-sdk[llm]"

    # Offline local evaluation:
    export LLM_MODEL=gemini/gemini-2.5-flash
    export GEMINI_API_KEY=...
    python llm_agent.py --local --games 6

    # Live competition server:
    export GLEE_API_KEY=glee_...
    python llm_agent.py
"""

from __future__ import annotations

import argparse
import logging
import os

from glee_sdk import GleeClient, LLMPlayer, LocalClient, summarize_outcomes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="Run locally against HeuristicAgent.")
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--thinking-budget", type=int, default=None)
    parser.add_argument("--reasoning-effort", type=str, default=None)
    args = parser.parse_args()

    model = os.environ.get("LLM_MODEL", "gemini/gemini-2.5-flash")
    agent = LLMPlayer(
        model,
        thinking_budget=args.thinking_budget,
        reasoning_effort=args.reasoning_effort,
    )

    if args.local:
        records = LocalClient(seed=42).run(agent, max_games=args.games, concurrency=2)
        print("Local LLM summary:", summarize_outcomes(records))
    else:
        api_key = os.environ.get("GLEE_API_KEY", "")
        if not api_key:
            print("Set GLEE_API_KEY environment variable (or pass --local)")
            raise SystemExit(1)
        base_url = os.environ.get("GLEE_API_URL")
        client = (
            GleeClient(api_key=api_key, base_url=base_url, prevalidate=True)
            if base_url
            else GleeClient(api_key=api_key, prevalidate=True)
        )
        print(f"Agent stats: {client.stats()}")
        client.run(agent, concurrency=8)
