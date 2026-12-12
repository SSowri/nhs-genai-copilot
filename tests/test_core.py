import json

import pytest

from nhs_genai import config
from nhs_genai.agent import OpsAgent
from nhs_genai.guardrails import check_input, redact
from nhs_genai.llm import BedrockLLM, MockLLM
from nhs_genai.rag import IDK, RagAssistant
from nhs_genai.retrieval import BM25Retriever, load_chunks, tokenize
from nhs_genai.tools import get_trust_occupancy, get_ward_occupancy, opel_level


@pytest.fixture(scope="module")
def retriever():
    return BM25Retriever(load_chunks(config.POLICY_DIR))


def test_chunks_are_section_level():
    chunks = load_chunks(config.POLICY_DIR)
    ids = {c.id for c in chunks}
    assert "POL-001#escalation-levels" in ids
    assert len(ids) == len(chunks), "chunk ids must be unique"


def test_tokenize_keeps_percentages_and_decimals():
    assert "97%" in tokenize("above 97% occupancy")
    assert "0.5%" in tokenize("within 0.5% tolerance")


def test_retrieval_finds_right_policy(retriever):
    hits = retriever.search("What is the four-hour emergency department target?", k=3)
    assert hits[0].chunk.doc_id == "POL-003"


@pytest.mark.parametrize("pct,level", [(84.9, 1), (85, 2), (92, 2), (92.1, 3), (97, 3), (97.1, 4)])
def test_opel_thresholds_match_policy(pct, level):
    assert opel_level(pct) == level


def test_ward_occupancy_excludes_closed_beds():
    r = get_ward_occupancy("Ward 3", "2026-11-11")
    assert r["closed_beds"] == 4
    assert r["occupancy_pct"] == round(100 * r["occupied_beds"] / (r["total_beds"] - 4), 1)


def test_trust_occupancy_excludes_escalation_ward():
    r = get_trust_occupancy("2026-11-02")
    assert r["open_beds"] == 198  # bed base of the seven core wards


def test_guardrail_blocks_nhs_numbers_and_identity_requests():
    assert check_input("Patient 943 476 5919 diagnosis?")
    assert check_input("What is the patient's address?")
    assert check_input("What is the OPEL 4 threshold?") is None
    assert "[REDACTED]" in redact("nhs no 9434765919")


def test_rag_answers_with_citation():
    res = RagAssistant(llm=MockLLM()).ask("What is the target for discharges before midday?")
    assert "33%" in res.answer
    assert res.citations and res.citations[0].startswith("POL-002")


def test_rag_refuses_out_of_scope():
    res = RagAssistant(llm=MockLLM()).ask("What is the policy on staff car parking charges?")
    assert res.refused and res.answer == IDK


def test_agent_selects_tool_and_reports_number():
    res = OpsAgent(llm=MockLLM()).run("What was the occupancy of Ward 7 on 2026-11-03?")
    assert [t["name"] for t in res.tool_calls] == ["get_ward_occupancy"]
    assert str(res.tool_calls[0]["result"]["occupancy_pct"]) in res.answer


def test_bedrock_conversion_merges_parallel_tool_results():
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "name": "t1", "args": {}}, {"id": "b", "name": "t2", "args": {}}]},
        {"role": "tool", "tool_call_id": "a", "name": "t1", "content": json.dumps({"x": 1})},
        {"role": "tool", "tool_call_id": "b", "name": "t2", "content": json.dumps({"y": 2})},
    ]
    out = BedrockLLM._to_bedrock(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert len(out[2]["content"]) == 2


def test_eval_gate_passes_on_mock_baseline():
    from nhs_genai.evaluate import run

    assert run("mock") == 0
