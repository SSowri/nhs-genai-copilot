"""Command line: python -m nhs_genai <command>."""

from __future__ import annotations

import argparse
import json
import sys

from . import config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nhs_genai", description="NHS-style GenAI demo: RAG, agent and evaluation")
    p.add_argument("--provider", default=None, help="mock | bedrock | azure (default: $LLM_PROVIDER or mock)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate-data", help="Rebuild the synthetic CSVs")
    a = sub.add_parser("ask", help="Ask the policy RAG assistant")
    a.add_argument("question")
    g = sub.add_parser("agent", help="Ask the operations agent")
    g.add_argument("question")
    e = sub.add_parser("eval", help="Run the evaluation and quality gate")
    e.add_argument("--judge", action="store_true", help="Add LLM-as-judge groundedness (real models only)")
    args = p.parse_args(argv)

    if args.cmd == "generate-data":
        from .synthetic import generate

        print(generate(config.STRUCTURED_DIR))
        return 0
    if args.cmd == "ask":
        from .llm import get_llm
        from .rag import RagAssistant

        r = RagAssistant(llm=get_llm(args.provider)).ask(args.question)
        print(r.answer)
        print(f"\nretrieved: {r.retrieved}\nlatency: {r.latency_s:.2f}s")
        return 0
    if args.cmd == "agent":
        from .agent import OpsAgent
        from .llm import get_llm

        r = OpsAgent(llm=get_llm(args.provider)).run(args.question)
        print(r.answer)
        print("\ntool calls:")
        for t in r.tool_calls:
            print(" -", t["name"], json.dumps(t["args"]))
        return 0
    if args.cmd == "eval":
        from .evaluate import run

        return run(args.provider, judge=args.judge)
    return 1


if __name__ == "__main__":
    sys.exit(main())
