## What failed

The preserved baseline scored 36/45 (80.0%). Its nine incorrect cases were `sql-13`; `rag-02`, `rag-06`, `rag-11`, `rag-12`, `rag-15`; and `agent-03`, `agent-04`, `agent-09`.

The final evaluation scores 42/45 (93.3%). Three cases remain incorrect:

- **`sql-11`:** The runner recorded `ValueError: A non-cancelled request must include every non-cancelled status, not restrict the query to a status subset.` The SQL was rejected by semantic validation, so the saved result has no executed SQL or answer value.
- **`rag-02`:** The answer cites the Expenses Policy and gives the receipt threshold and 10-working-day payment timeframe, but omits the 21-day claim submission deadline. The expected-number check for that deadline is false.
- **`agent-07`:** SerpAPI returned research results, but repeated Wikipedia responses failed JSON parsing. The agent produced an incomplete report, which the evaluator judged incomplete and unsupported.

Compared with baseline, `sql-13`, `rag-06`, `rag-11`, `rag-12`, `rag-15`, `agent-03`, `agent-04`, and `agent-09` are now correct. `sql-11` and `agent-07` are regressions; `rag-02` remains incorrect.

## What I changed

- **SQL (`src/sql_assistant.py`, `prompts/nl2sql_system.md`):** Added schema-based month/year date bounds and validation so a named month uses its first day through the first day of the next month. Added schema-derived readable display-field guidance and validation for entity-ranking queries. Preserved SELECT-only SQL validation and existing delivered/non-cancelled status checks. Added synthetic regression coverage in `tests/test_sql_assistant.py`.
- **RAG (`src/rag.py`, `prompts/grounded_answer.md`):** Added quantitative handling for entitlement, allowance, and limit questions; action-aware checks that distinguish submission, approval, and payment deadlines; improved splitting and independent retrieval for multi-clause questions; and an extractive response for numbered workflow steps copied from retrieved passages. Answers remain tied to retrieved source/page evidence. Added focused tests in `tests/test_rag.py`.
- **Agent/Wikipedia (`src/agent.py`):** Added bounded retries for malformed Wikipedia JSON responses, including lazy page fields and search fallback; rejects empty or unexpected page data and non-Wikipedia URLs; and avoids repeating already successful SerpAPI calls. Required tools, source grounding, URL validation, and tool-call limits remain enforced. Added tests in `tests/test_agent.py`.

The evaluation test set, baseline, feedback, and scoring rules were not changed.

## Why

Month-specific SQL bounds prevent a request for one month from including an entire year. Schema inspection lets ranking queries return readable entity names without assuming a particular database column. The SQL semantic checks continue to reject unsafe or contradictory queries.

RAG now evaluates each requested fact independently, requires relevant numerical evidence, and distinguishes deadlines by the action named in the source. For procedural questions, it can quote numbered steps already present in retrieved passages rather than relying on an incomplete generated summary. Unsupported facts must remain unsupported.

Wikipedia retries address transient malformed responses at the installed client's JSON parsing boundary. Page validation prevents empty or unexpected responses from being treated as research evidence. Reusing successful search results avoids needless repeat calls while preserving the requirement for grounded sources.

## Result

The final saved evaluation is copied from the verified `eval/after_final_candidate.json` output. It contains 45 unique results matching the unchanged test set.

| Component | Baseline | Final |
|---|---:|---:|
| SQL | 14/15 (93.3%) | 14/15 (93.3%) |
| RAG | 10/15 (66.7%) | 14/15 (93.3%) |
| Agent | 12/15 (80.0%) | 14/15 (93.3%) |
| **Overall** | **36/45 (80.0%)** | **42/45 (93.3%)** |

- **Remaining failures:** `sql-11`, `rag-02`, `agent-07`.
- **Langfuse:** 45/45 unique traces verified; no failed trace case IDs; `evaluation_complete: true`.
- **Tests:** Full unit suite passed: 84 passed, with 4 deprecation warnings.
- The measured result is from the saved evaluation JSON; no correctness values were manually changed.
