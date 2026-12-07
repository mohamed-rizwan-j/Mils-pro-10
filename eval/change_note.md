## What failed

The preserved Midstone 8 baseline scored 36/45 (80.0%) and had nine failures:

- **SQL:** `sql-13` returned customer ID `C123` instead of the readable customer name.
- **RAG:** `rag-02`, `rag-06`, `rag-11`, `rag-12`, and `rag-15` failed on incomplete multi-fact answers, a false refusal, or confusing submission and payment deadlines.
- **Agent:** `agent-03` had a report validation `ValueError`; `agent-04` recorded an `OpenAITimeoutError`; `agent-09` recorded Wikipedia JSON parsing failures. The baseline artifacts did not preserve more detailed diagnostics for every failure.

The completed Midstone 10 run also regressed four previously correct cases:

- **SQL `sql-10`:** the question asks for delivered orders, but generated SQL included both `delivered` and `shipped`, returning 1,680 instead of 1,646.
- **SQL `sql-15`:** generated SQL required an order status to be both `delivered` and `shipped`, so it returned no rows instead of the expected `Spices` category.
- **RAG `rag-10`:** the question asks for the domestic travel per diem (expected 2,250); the answer returned a generic “Per diem” passage without the amount.
- **Agent `agent-05`:** report generation failed with `ValueError: Report citations must use only URLs returned by research tools.` No report was returned for scoring.

## What I changed

- **SQL:** `src/sql_assistant.py` derives readable entity display fields and date columns from database schema metadata. It adds bounded calendar-year filtering and validation. `prompts/nl2sql_system.md` describes the year-range format. `tests/test_sql_assistant.py` covers ranking, aggregate, bounded year, and read-only behavior.
- **RAG:** `src/rag.py` separates explicit multi-part requests, retrieves evidence per part, and accepts model answers only with exact retrieved quotes and matching source/page metadata. It can return a matching passage verbatim when the model falsely refuses. `prompts/grounded_answer.md` specifies fact-level evidence and citation requirements. `tests/test_rag.py` covers supported, partial, unsupported, and incorrectly attributed facts.
- **Agent:** `src/agent.py` retries transient Wikipedia JSON parsing and report timeouts, preserves diagnostics, and parses URLs with balanced parentheses while keeping citations restricted to returned sources. `tests/test_agent.py` covers these paths.
- **Trace verification:** `eval/langfuse_tracing.py` now uses a bounded read-back retry window for Langfuse ingestion delay, without relaxing trace ID, root, case ID, or component checks. `tests/test_eval_runner.py` covers delayed root visibility.
- The evaluation cases, expected answers, and correctness rules were not changed.

## Why

Schema-derived SQL guidance and validation aim to make display-field selection and calendar-year filters more reliable while preserving SELECT-only execution. Per-part RAG retrieval and exact quote/source/page checks aim to prevent one fact from displacing another and avoid unsupported citations. Bounded agent retries address transient tool/report failures; balanced URL parsing preserves valid source URLs. The longer Langfuse read-back window accommodates the SDK's documented 15–30 second server-side ingestion delay while retaining strict verification. These changes explain the implementation intent; benchmark results below show where they did and did not succeed.

## Result

The documented comparison command, `python compare.py eval/before.json eval/after.json`, compared all 45 case IDs exactly once in each file. The after run records `evaluation_complete: true` and used the configured local Ollama model `llama3.2:3b`.

| Component | Before | After |
|---|---:|---:|
| SQL | 14/15 (93.3%) | 12/15 (80.0%) |
| RAG | 10/15 (66.7%) | 9/15 (60.0%) |
| Agent | 12/15 (80.0%) | 14/15 (93.3%) |
| **Overall** | **36/45 (80.0%)** | **35/45 (77.8%)** |

Overall accuracy decreased by 2.2 percentage points, with one fewer correct case.

- **Fixed:** `agent-03`, `agent-04`, `agent-09`.
- **Regressed:** `agent-05`, `rag-10`, `sql-10`, `sql-15`.
- **Still failing from baseline:** `sql-13`, `rag-02`, `rag-06`, `rag-11`, `rag-12`, `rag-15`.
- **Unchanged and correct:** `agent-01`, `agent-02`, `agent-06`, `agent-07`, `agent-08`, `agent-10`, `agent-11`, `agent-12`, `agent-13`, `agent-14`, `agent-15`; `rag-01`, `rag-03`, `rag-04`, `rag-05`, `rag-07`, `rag-08`, `rag-09`, `rag-13`, `rag-14`; `sql-01`, `sql-02`, `sql-03`, `sql-04`, `sql-05`, `sql-06`, `sql-07`, `sql-08`, `sql-09`, `sql-11`, `sql-12`, `sql-14`.
- **Remaining failures:** 10 total — `agent-05`; `rag-02`, `rag-06`, `rag-10`, `rag-11`, `rag-12`, `rag-15`; `sql-10`, `sql-13`, `sql-15`.
- **Validation:** all 45 IDs matched the unchanged test set with no duplicates or missing IDs. The test-set SHA-256 remains `2031da45216d203a0cd7824bdf8e6f5aee5329963ec0c0186df9b8954f9c91ac`; baseline SHA-256 remains `d8369cddda52e2614a342dd472fe970c2782ce37edad70cdcb3df0d9fa20f9e8`.
- **Tests:** the prior full unit suite reported 59 passed; after the Langfuse retry adjustment, `python -m pytest tests/test_eval_runner.py -q` reported 13 passed.
- **Artifact hashes:** `eval/after.json` SHA-256 `2443758c4e221ace8896055e17df6ba6c3550cd6b21d2ff73fe49574609ef10f`; `eval/feedback.jsonl` SHA-256 `5e8ae7dbbfc923f0d26718c8de33a996df923c3a4f0f4d5114fff23cf2085e57` (preserved).
