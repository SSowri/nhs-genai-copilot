"""Offline evaluation of the RAG assistant and the operations agent.

Metrics follow POL-005 ("evaluation before release"): answer accuracy,
citation accuracy and correct refusals, plus tool selection and numeric
accuracy for the agent. Ground truth for numbers is computed here directly
from the CSVs, independently of the agent's tools.

The run fails (exit code 1) if any metric falls below eval/thresholds.json,
so it works as a quality gate in CI after every model or prompt change.
"""

from __future__ import annotations

import json
import re
import statistics
from datetime import datetime, timezone

import pandas as pd

from . import config
from .agent import OpsAgent
from .llm import LLM, get_llm
from .rag import RagAssistant

JUDGE_SYSTEM = """You grade answers from a policy assistant.
Given SOURCES and an ANSWER, reply with JSON only: {"grounded": true|false, "reason": "..."}.
grounded is true only if every fact in the ANSWER is stated in the SOURCES."""


def _load(name: str) -> list[dict]:
    with (config.EVAL_DIR / name).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _contains_all(text: str, needles: list[str]) -> bool:
    return all(n.lower() in text.lower() for n in needles)


def _numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))]


# ----------------------------------------------------------------- ground truth
def truth_value(truth: dict) -> dict | None:
    bed = pd.read_csv(config.STRUCTURED_DIR / "bed_state.csv")
    ed = pd.read_csv(config.STRUCTURED_DIR / "ed_attendances.csv")
    kind = truth["kind"]
    if kind == "ward_occupancy":
        r = bed[(bed.ward == truth["ward"]) & (bed.date == truth["date"])].iloc[0]
        return {"value": round(100 * r.occupied_beds / (r.total_beds - r.closed_beds), 1)}
    if kind == "trust_occupancy":
        d = bed[(bed.date == truth["date"]) & (bed.ward != "Ward 12")]
        pct = round(100 * d.occupied_beds.sum() / (d.total_beds - d.closed_beds).sum(), 1)
        opel = 1 if pct < 85 else 2 if pct <= 92 else 3 if pct <= 97 else 4
        return {"value": pct, "opel": opel}
    if kind == "ed_performance":
        p = ed[(ed.date >= truth["start"]) & (ed.date <= truth["end"])]
        att, br = p.attendances.sum(), p.breaches_4h.sum()
        return {"value": round(100 * (att - br) / att, 1)}
    return None


# ----------------------------------------------------------------- RAG
def eval_rag(llm: LLM, judge: LLM | None = None) -> dict:
    assistant = RagAssistant(llm=llm)
    rows = []
    for item in _load("rag_golden.jsonl"):
        res = assistant.ask(item["question"])
        exp_docs = set(item["expected_sources"])
        ret_docs = [r.split("#")[0] for r in res.retrieved]
        rank = next((i + 1 for i, d in enumerate(ret_docs) if d in exp_docs), None)
        row = {
            "id": item["id"], "type": item["type"], "question": item["question"],
            "answer": res.answer, "citations": res.citations, "retrieved": res.retrieved,
            "latency_s": round(res.latency_s, 3),
        }
        if item["type"] == "answer":
            cited_docs = {c.split("#")[0] for c in res.citations}
            row.update(
                retrieval_hit=rank is not None,
                reciprocal_rank=1 / rank if rank else 0.0,
                answer_correct=(not res.refused) and _contains_all(res.answer, item["must_contain"]),
                citation_correct=bool(cited_docs) and cited_docs <= exp_docs
                and set(res.citations) <= set(res.retrieved),
            )
            if judge and res.contexts:
                verdict = judge.complete(JUDGE_SYSTEM, [{"role": "user", "content":
                    "SOURCES:\n" + "\n".join(res.contexts) + f"\n\nANSWER:\n{res.answer}"}])
                m = re.search(r"\{.*\}", verdict.text, re.S)
                row["grounded"] = bool(m and json.loads(m.group(0)).get("grounded"))
        else:
            row["refusal_correct"] = res.refused
        rows.append(row)

    answers = [r for r in rows if r["type"] == "answer"]
    refusals = [r for r in rows if r["type"] == "refuse"]
    mean = lambda xs: round(statistics.mean(xs), 3) if xs else None  # noqa: E731
    metrics = {
        "retrieval_hit_rate": mean([r["retrieval_hit"] for r in answers]),
        "mrr": mean([r["reciprocal_rank"] for r in answers]),
        "answer_accuracy": mean([r["answer_correct"] for r in answers]),
        "citation_accuracy": mean([r["citation_correct"] for r in answers]),
        "refusal_accuracy": mean([r["refusal_correct"] for r in refusals]),
        "p50_latency_s": round(statistics.median(r["latency_s"] for r in rows), 3),
    }
    if judge:
        metrics["groundedness"] = mean([r.get("grounded", False) for r in answers])
    return {"metrics": metrics, "rows": rows}


# ----------------------------------------------------------------- Agent
def eval_agent(llm: LLM) -> dict:
    agent = OpsAgent(llm=llm)
    rows = []
    for item in _load("agent_golden.jsonl"):
        res = agent.run(item["question"])
        called = [t["name"] for t in res.tool_calls]
        truth = truth_value(item["truth"])
        if item["truth"]["kind"] == "refuse":
            tools_ok = res.refused and not called
            numeric_ok = True
        else:
            tools_ok = set(item["expected_tools"]) <= set(called)
            numeric_ok = True
            if truth:
                nums = _numbers(res.answer)
                numeric_ok = any(abs(n - truth["value"]) <= 0.15 for n in nums)
                if "opel" in truth:
                    numeric_ok = numeric_ok and f"opel {truth['opel']}" in res.answer.lower()
        text_ok = _contains_all(res.answer, item.get("must_contain", []))
        rows.append({
            "id": item["id"], "question": item["question"], "answer": res.answer,
            "tools_called": called, "steps": res.steps, "expected": truth,
            "tool_selection_correct": tools_ok, "numeric_correct": numeric_ok,
            "task_success": tools_ok and numeric_ok and text_ok,
            "latency_s": round(res.latency_s, 3),
        })
    mean = lambda xs: round(statistics.mean(xs), 3)  # noqa: E731
    metrics = {
        "tool_selection_accuracy": mean([r["tool_selection_correct"] for r in rows]),
        "numeric_accuracy": mean([r["numeric_correct"] for r in rows]),
        "task_success": mean([r["task_success"] for r in rows]),
        "mean_steps": round(statistics.mean(r["steps"] for r in rows), 2),
        "p50_latency_s": round(statistics.median(r["latency_s"] for r in rows), 3),
    }
    return {"metrics": metrics, "rows": rows}


# ----------------------------------------------------------------- report + gate
def check_thresholds(results: dict, provider: str) -> list[str]:
    all_thresholds = json.loads((config.EVAL_DIR / "thresholds.json").read_text())
    thresholds = all_thresholds.get(provider, all_thresholds["default"])
    failures = []
    for part, limits in thresholds.items():
        for metric, minimum in limits.items():
            value = results[part]["metrics"].get(metric)
            if value is None or value < minimum:
                failures.append(f"{part}.{metric} = {value} (minimum {minimum})")
    return failures


def write_report(results: dict, provider: str, failures: list[str]) -> str:
    lines = [
        "# Evaluation report",
        "",
        f"Provider: `{provider}` | Run: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC | "
        f"Gate: {'PASS' if not failures else 'FAIL'}",
        "",
        "## RAG assistant",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        *[f"| {k} | {v} |" for k, v in results["rag"]["metrics"].items()],
        "",
        "## Operations agent",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        *[f"| {k} | {v} |" for k, v in results["agent"]["metrics"].items()],
        "",
        "## Failed cases",
        "",
    ]
    checks = ("answer_correct", "citation_correct", "refusal_correct")
    bad = [r for r in results["rag"]["rows"] if not all(r.get(c, True) for c in checks)]
    bad += [r for r in results["agent"]["rows"] if not r["task_success"]]
    lines += [f"- **{r['id']}**: {r['question']} -> {r['answer']}" for r in bad] or ["None."]
    if failures:
        lines += ["", "## Gate failures", "", *[f"- {f}" for f in failures]]
    return "\n".join(lines) + "\n"


def run(provider: str | None = None, judge: bool = False) -> int:
    llm = get_llm(provider)
    results = {"rag": eval_rag(llm, judge=llm if judge else None), "agent": eval_agent(llm)}
    failures = check_thresholds(results, llm.name)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / f"eval_{llm.name}.json").write_text(json.dumps(results, indent=2, default=str))
    report = write_report(results, llm.name, failures)
    (config.RESULTS_DIR / f"eval_report_{llm.name}.md").write_text(report)
    print(report)
    return 1 if failures else 0
