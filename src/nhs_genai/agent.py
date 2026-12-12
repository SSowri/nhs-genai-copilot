"""A tool-using operations agent: combines live (synthetic) data with policy."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .guardrails import check_input
from .llm import LLM, get_llm
from .tools import TOOL_SPECS, TOOLS

SYSTEM = """You are an operational flow assistant for Northbridge Valley NHS Foundation Trust.
Use the tools to get numbers; never guess or calculate figures yourself.
When the user asks what to do, look up the relevant policy with search_policies
and cite its source id in square brackets.
Answer in two or three plain sentences with the figures and dates.
Never output patient-identifiable information."""

MAX_STEPS = 6


@dataclass
class AgentResult:
    question: str
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    steps: int = 0
    refused: bool = False
    latency_s: float = 0.0


class OpsAgent:
    def __init__(self, llm: LLM | None = None):
        self.llm = llm or get_llm()

    def run(self, question: str) -> AgentResult:
        t0 = time.perf_counter()
        refusal = check_input(question)
        if refusal:
            return AgentResult(question, refusal, refused=True, latency_s=time.perf_counter() - t0)

        messages: list[dict] = [{"role": "user", "content": question}]
        trace: list[dict] = []
        for step in range(1, MAX_STEPS + 1):
            reply = self.llm.complete(SYSTEM, messages, tools=TOOL_SPECS)
            if not reply.tool_calls:
                return AgentResult(question, reply.text.strip(), trace, step, latency_s=time.perf_counter() - t0)

            messages.append({
                "role": "assistant",
                "content": reply.text,
                "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in reply.tool_calls],
            })
            for call in reply.tool_calls:
                fn = TOOLS.get(call.name)
                try:
                    result = fn(**call.args) if fn else {"error": f"Unknown tool {call.name}"}
                except TypeError as exc:  # bad arguments from the model
                    result = {"error": str(exc)}
                trace.append({"name": call.name, "args": call.args, "result": result})
                messages.append({
                    "role": "tool", "tool_call_id": call.id, "name": call.name,
                    "content": json.dumps(result, default=str),
                })

        return AgentResult(question, "Stopped: too many steps.", trace, MAX_STEPS, latency_s=time.perf_counter() - t0)
