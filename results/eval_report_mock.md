# Evaluation report

Provider: `mock` | Run: 2026-12-12 14:54 UTC | Gate: PASS

## RAG assistant

| Metric | Value |
| --- | --- |
| retrieval_hit_rate | 1 |
| mrr | 1.0 |
| answer_accuracy | 0.882 |
| citation_accuracy | 1 |
| refusal_accuracy | 1 |
| p50_latency_s | 0.0 |

## Operations agent

| Metric | Value |
| --- | --- |
| tool_selection_accuracy | 1 |
| numeric_accuracy | 1 |
| task_success | 0.75 |
| mean_steps | 2 |
| p50_latency_s | 0.001 |

## Failed cases

- **rag-02**: Who must be informed at OPEL 4 and how quickly? -> - OPEL 4: occupancy is above 97%. [POL-001#escalation-levels]
- **rag-15**: Who approves the release of an AI assistant? -> Every AI assistant needs an evaluation report before release, covering answer accuracy, citation accuracy and correct refusals. [POL-005#evaluation-before-release]
- **agent-04**: Trust occupancy on 2026-11-27: what escalation action does policy require? -> Trust general and acute occupancy on 2026-11-27 was 93.9% (186 of 198 open beds), which is OPEL 3. The trust uses four escalation levels aligned to OPEL (Operational Pressures Escalation Levels). [POL-001#escalation-levels]
- **agent-06**: Did the emergency department meet the four-hour target between 2026-11-22 and 2026-11-30? -> From 2026-11-22 to 2026-11-30 the ED had 2944 attendances and 914 four-hour breaches, so 69.0% were seen within four hours. There were 34 decision-to-admit waits over 12 hours. The emergency department publishes daily attendances and four-hour breaches to the data warehouse by 07:00 the next morning. [POL-003#reporting]
