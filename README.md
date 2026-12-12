# NHS GenAI Copilot: RAG, agent and evaluation gate

A working example of how to put a generative AI assistant into an NHS-style organisation **safely**. It answers policy questions with citations, uses tools to query operational data, refuses patient-identifiable requests, and must pass an automated evaluation before release.

It runs on **Amazon Bedrock** (Converse API with tool use) or **Azure OpenAI / Microsoft Foundry** with no code changes. An offline mock model lets the tests and CI run without cloud keys.

> All data is synthetic, for a fictional trust ("Northbridge Valley NHS Foundation Trust"). There is no real patient, staff or trust data, and the policies are not real NHS guidance.

## What it shows

| Capability | Where |
| --- | --- |
| RAG over policy documents with section-level citations and "I don't know" when unsupported | `src/nhs_genai/rag.py`, `retrieval.py` |
| Tool-using agent that combines operational data (bed state, ED performance) with policy | `src/nhs_genai/agent.py`, `tools.py` |
| One provider interface for Amazon Bedrock, Azure OpenAI / Foundry and an offline mock | `src/nhs_genai/llm.py` |
| Information governance guardrails: NHS-number detection, identity requests refused, log redaction | `src/nhs_genai/guardrails.py` |
| Evaluation: retrieval hit rate, MRR, answer and citation accuracy, refusal accuracy, tool selection, numeric accuracy, optional LLM-as-judge groundedness | `src/nhs_genai/evaluate.py`, `eval/` |
| Release gate in CI: the build fails if any metric drops below its threshold | `.github/workflows/ci.yml`, `eval/thresholds.json` |

## Architecture

```mermaid
flowchart LR
    U[User question] --> G{IG guardrail}
    G -- patient-identifiable --> R[Refuse and redirect]
    G -- ok --> C{RAG or agent}
    C -- policy question --> RET[BM25 retriever<br/>section chunks]
    RET --> P[(Approved policies<br/>POL-001..006)]
    RET --> LLM1[LLM: answer only from sources,<br/>cite source ids]
    C -- operational question --> A[Agent loop]
    A <--> LLM2[LLM with tool use]
    A --> T1[get_ward_occupancy]
    A --> T2[get_trust_occupancy + OPEL]
    A --> T3[get_ed_performance]
    A --> T4[search_policies]
    T1 & T2 & T3 --> D[(Synthetic bed state<br/>and ED data)]
    subgraph Providers
      B[Amazon Bedrock]
      Z[Azure OpenAI / Foundry]
      M[Offline mock]
    end
    LLM1 -.-> Providers
    LLM2 -.-> Providers
    E[Evaluation harness<br/>golden sets + thresholds] --> C
```

## Quick start (no cloud account needed)

```bash
git clone https://github.com/ssowri/nhs-genai-copilot.git
cd nhs-genai-copilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m nhs_genai ask "What is the target for discharges before midday?"
python -m nhs_genai agent "What was the occupancy of Ward 7 on 2026-11-03?"
python -m nhs_genai eval
pytest -q
```

## Run on Amazon Bedrock

1. In the Bedrock console, enable access to a model that supports tool use in the Converse API (for example Anthropic Claude or Amazon Nova) in your region.
2. Configure AWS credentials (`aws configure` or SSO) with `bedrock:InvokeModel` permission.
3. Run:

```bash
pip install -e ".[aws]"
export AWS_REGION=eu-west-2
export BEDROCK_MODEL_ID=anthropic.claude-3-haiku-20240307-v1:0   # any enabled model id
python -m nhs_genai --provider bedrock agent "Trust occupancy on 2026-11-27: what escalation action does policy require?"
python -m nhs_genai --provider bedrock eval --judge
```

## Run on Azure OpenAI or Microsoft Foundry

```bash
pip install -e ".[azure]"
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
python -m nhs_genai --provider azure eval --judge
```

## Evaluation

The evaluation follows the trust's own (synthetic) AI policy, POL-005: no release without evidence of accuracy, correct citations and correct refusals, and re-evaluation after any model or prompt change.

- `eval/rag_golden.jsonl`: 17 answerable policy questions with expected sources and facts, plus 4 that must be refused (NHS number, identity request, two out-of-scope questions).
- `eval/agent_golden.jsonl`: 8 operational tasks. Ground-truth numbers are recomputed directly from the CSVs, independently of the agent's tools.
- `eval/thresholds.json`: minimum scores. Real models are held to the `default` bar; CI runs the `mock` baseline on every commit to catch regressions in retrieval, guardrails and tools.

Reports are written to `results/eval_report_<provider>.md`.

### Baseline result (offline mock)

| RAG metric | Mock | Agent metric | Mock |
| --- | --- | --- | --- |
| Retrieval hit rate | 1.00 | Tool selection accuracy | 1.00 |
| MRR | 1.00 | Numeric accuracy | 1.00 |
| Answer accuracy | 0.88 | Task success | 0.75 |
| Citation accuracy | 1.00 | Mean steps | 2.0 |
| Refusal accuracy | 1.00 | | |

The mock picks one source sentence, so it fails questions that need two facts combined (for example "who must be informed at OPEL 4 **and how quickly**"). Those failures are listed in the report on purpose: they are what a real model should fix, and the gate shows whether it does.

## Design decisions

- **Retrieval is BM25 over section-level chunks.** It is transparent, needs no embedding service, and section ids make citations auditable. The `Retriever` interface is small, so it can be swapped for Amazon Bedrock Knowledge Bases, Azure AI Search or a vector store.
- **The model never calculates figures.** Numbers come from tools over governed data; the model only explains them. This avoids made-up statistics in operational reporting.
- **Guardrails run before the model.** Patient-identifiable requests are refused without calling the model, and logs are redacted.
- **Provider-neutral messages.** The same agent loop runs on Bedrock's Converse API and on OpenAI-style tool calling.

## Roadmap

- Amazon Bedrock Knowledge Bases and Guardrails as alternative retriever and guardrail backends
- Hybrid retrieval (BM25 + embeddings) with a reranker
- Model Context Protocol (MCP) server exposing the operational tools
- Cost and token tracking in the evaluation report

## Licence

MIT. Synthetic data only.
