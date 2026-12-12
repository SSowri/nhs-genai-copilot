"""Retrieval-augmented answers about trust policy, with citations and refusals."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import config
from .guardrails import check_input
from .llm import LLM, get_llm
from .retrieval import BM25Retriever, Hit, load_chunks

SYSTEM = """You are a policy assistant for Northbridge Valley NHS Foundation Trust.
Answer ONLY from the sources provided. Keep answers to one or two sentences.
After each fact, cite its source id in square brackets, e.g. [POL-001#escalation-levels].
If the sources do not contain the answer, reply exactly:
"I don't know based on the approved documents."
Never output patient-identifiable information."""

IDK = "I don't know based on the approved documents."


@dataclass
class RagAnswer:
    question: str
    answer: str
    citations: list[str]
    retrieved: list[str]
    refused: bool
    latency_s: float
    contexts: list[str] = field(default_factory=list)


class RagAssistant:
    def __init__(self, llm: LLM | None = None, retriever: BM25Retriever | None = None, top_k: int = config.TOP_K):
        self.llm = llm or get_llm()
        self.retriever = retriever or BM25Retriever(load_chunks(config.POLICY_DIR))
        self.top_k = top_k

    @staticmethod
    def build_prompt(question: str, hits: list[Hit]) -> str:
        sources = "\n".join(f'<source id="{h.chunk.id}">{h.chunk.text}</source>' for h in hits)
        return f"Sources:\n{sources}\n\nQuestion: {question}"

    def ask(self, question: str) -> RagAnswer:
        t0 = time.perf_counter()
        refusal = check_input(question)
        if refusal:
            return RagAnswer(question, refusal, ["POL-005#personal-data"], [], True, time.perf_counter() - t0)

        hits = self.retriever.search(question, k=self.top_k)
        retrieved = [h.chunk.id for h in hits]
        if not hits or hits[0].score < config.MIN_RETRIEVAL_SCORE or hits[0].matched < config.MIN_MATCHED_TERMS:
            return RagAnswer(question, IDK, [], retrieved, True, time.perf_counter() - t0)

        reply = self.llm.complete(SYSTEM, [{"role": "user", "content": self.build_prompt(question, hits)}])
        text = reply.text.strip()
        citations = sorted(set(re.findall(r"\[(POL-\d{3}#[a-z0-9-]+)\]", text)))
        refused = text.startswith("I don't know")
        return RagAnswer(
            question, text, citations, retrieved, refused, time.perf_counter() - t0,
            contexts=[h.chunk.text for h in hits],
        )
