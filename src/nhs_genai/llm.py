"""Model providers behind one small interface.

Messages use a neutral format so the RAG and agent code run unchanged on
Amazon Bedrock (Converse API), Azure OpenAI / Microsoft Foundry, or the
offline mock used in tests and CI.

Neutral messages:
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "args"}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str (JSON)}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from . import config


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLM:
    name = "base"

    def complete(self, system: str, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        raise NotImplementedError


# --------------------------------------------------------------------------- Bedrock
class BedrockLLM(LLM):
    name = "bedrock"

    def __init__(self, model_id: str = config.BEDROCK_MODEL_ID, region: str = config.BEDROCK_REGION):
        import boto3  # optional dependency: pip install .[aws]

        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = model_id

    @staticmethod
    def _to_bedrock(messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": [{"text": m["content"]}]})
            elif m["role"] == "assistant":
                blocks: list[dict] = [{"text": m["content"]}] if m.get("content") else []
                for tc in m.get("tool_calls", []):
                    blocks.append({"toolUse": {"toolUseId": tc["id"], "name": tc["name"], "input": tc["args"]}})
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {
                    "toolResult": {
                        "toolUseId": m["tool_call_id"],
                        "content": [{"json": json.loads(m["content"])}],
                        "status": "success",
                    }
                }
                # Converse expects all tool results for one turn in a single user message
                if out and out[-1]["role"] == "user" and "toolResult" in out[-1]["content"][0]:
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    def complete(self, system, messages, tools=None):
        kwargs: dict[str, Any] = {
            "modelId": self.model_id,
            "system": [{"text": system}],
            "messages": self._to_bedrock(messages),
            "inferenceConfig": {"maxTokens": 800, "temperature": 0},
        }
        if tools:
            kwargs["toolConfig"] = {
                "tools": [
                    {"toolSpec": {"name": t["name"], "description": t["description"],
                                  "inputSchema": {"json": t["parameters"]}}}
                    for t in tools
                ]
            }
        resp = self.client.converse(**kwargs)
        text, calls = "", []
        for block in resp["output"]["message"]["content"]:
            if "text" in block:
                text += block["text"]
            elif "toolUse" in block:
                tu = block["toolUse"]
                calls.append(ToolCall(tu["toolUseId"], tu["name"], tu["input"]))
        usage = resp.get("usage", {})
        return Reply(text, calls, usage.get("inputTokens", 0), usage.get("outputTokens", 0))


# --------------------------------------------------------------------------- Azure
class AzureLLM(LLM):
    """Azure OpenAI or a Microsoft Foundry model deployment (OpenAI-compatible)."""

    name = "azure"

    def __init__(self, deployment: str = config.AZURE_DEPLOYMENT):
        import os

        from openai import AzureOpenAI  # optional dependency: pip install .[azure]

        self.client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=config.AZURE_API_VERSION,
        )
        self.deployment = deployment

    @staticmethod
    def _to_openai(system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({
                    "role": "assistant",
                    "content": m.get("content") or None,
                    "tool_calls": [
                        {"id": tc["id"], "type": "function",
                         "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])}}
                        for tc in m["tool_calls"]
                    ],
                })
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def complete(self, system, messages, tools=None):
        kwargs: dict[str, Any] = {
            "model": self.deployment,
            "messages": self._to_openai(system, messages),
            "temperature": 0,
            "max_tokens": 800,
        }
        if tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = [
            ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}"))
            for tc in (msg.tool_calls or [])
        ]
        u = resp.usage
        return Reply(msg.content or "", calls, u.prompt_tokens if u else 0, u.completion_tokens if u else 0)


# --------------------------------------------------------------------------- Mock
class MockLLM(LLM):
    """Deterministic offline model, so tests and CI run without cloud keys.

    RAG: returns the source sentence that best overlaps the question, with its
    citation. Agent: routes the question to a tool by simple rules, then writes
    the answer from the tool result. It is a baseline, not a real model.
    """

    name = "mock"

    def complete(self, system, messages, tools=None):
        if tools:
            return self._agent_step(messages)
        return Reply(self._extractive_answer(messages[-1]["content"]))

    # ---- RAG
    @staticmethod
    def _extractive_answer(prompt: str) -> str:
        from .retrieval import tokenize

        question = prompt.split("Question:", 1)[-1].strip()
        q = set(tokenize(question))
        best: list[tuple[float, str, str]] = []
        for sid, body in re.findall(r'<source id="([^"]+)">(.*?)</source>', prompt, re.S):
            for sent in re.split(r"(?<=[.!?])\s+", body.strip()):
                s = set(tokenize(sent))
                if not s:
                    continue
                overlap = len(q & s)
                best.append((overlap + 0.01 * len(s & q) / len(s), sent.strip(), sid))
        best.sort(key=lambda x: x[0], reverse=True)
        if not best or best[0][0] < 2:
            return "I don't know based on the approved documents."
        top = best[0]
        return f"{top[1]} [{top[2]}]"

    # ---- Agent
    _id = 0

    def _call(self, name: str, **args) -> Reply:
        MockLLM._id += 1
        return Reply("", [ToolCall(f"mock-{MockLLM._id}", name, args)])

    def _agent_step(self, messages: list[dict]) -> Reply:
        question = next(m["content"] for m in messages if m["role"] == "user")
        ql = question.lower()
        results = [(m["name"], json.loads(m["content"])) for m in messages if m["role"] == "tool"]
        called = {name for name, _ in results}
        dates = re.findall(r"\d{4}-\d{2}-\d{2}", question)
        ward = re.search(r"ward\s+\d+", ql)

        if not results:
            if ward and dates:
                return self._call("get_ward_occupancy", ward=ward.group(0).title(), date=dates[0])
            if re.search(r"\b(a&e|emergency|four-hour|4-hour|ed)\b", ql) and dates:
                return self._call("get_ed_performance", start_date=dates[0], end_date=dates[-1])
            if re.search(r"trust|opel|overall|site", ql) and dates:
                return self._call("get_trust_occupancy", date=dates[0])
            return self._call("search_policies", query=question)

        # Chain a policy lookup when the user asks what to do about the numbers
        if "search_policies" not in called and re.search(r"action|what should|escalat|do we need|target", ql):
            name, res = results[0]
            if name == "get_trust_occupancy" and "opel_level" in res:
                return self._call("search_policies", query=f"OPEL {res['opel_level']} occupancy escalation action")
            if name == "get_ed_performance":
                return self._call("search_policies", query="four-hour standard target percentage")

        return Reply(self._summarise(results, question))

    @staticmethod
    def _summarise(results, question) -> str:
        parts = []
        for name, r in results:
            if "error" in r:
                parts.append(r["error"])
            elif name == "get_ward_occupancy":
                parts.append(
                    f"{r['ward']} was at {r['occupancy_pct']}% occupancy on {r['date']} "
                    f"({r['occupied_beds']} occupied, {r['closed_beds']} closed, {r['total_beds']} total beds)."
                )
            elif name == "get_trust_occupancy":
                parts.append(
                    f"Trust general and acute occupancy on {r['date']} was {r['occupancy_pct']}% "
                    f"({r['occupied_beds']} of {r['open_beds']} open beds), which is OPEL {r['opel_level']}."
                )
            elif name == "get_ed_performance":
                parts.append(
                    f"From {r['start_date']} to {r['end_date']} the ED had {r['attendances']} attendances "
                    f"and {r['breaches_4h']} four-hour breaches, so {r['within_4h_pct']}% were seen within four hours. "
                    f"There were {r['dta_waits_over_12h']} decision-to-admit waits over 12 hours."
                )
            elif name == "search_policies" and r["results"]:
                prompt = "".join(
                    f'<source id="{h["source"]}">{h["text"]}</source>' for h in r["results"]
                ) + f"\nQuestion: {question}"
                parts.append(MockLLM._extractive_answer(prompt))
        return " ".join(parts)


def get_llm(name: str | None = None) -> LLM:
    name = (name or config.PROVIDER).lower()
    if name == "bedrock":
        return BedrockLLM()
    if name == "azure":
        return AzureLLM()
    if name == "mock":
        return MockLLM()
    raise ValueError(f"Unknown provider '{name}'. Use mock, bedrock or azure.")
