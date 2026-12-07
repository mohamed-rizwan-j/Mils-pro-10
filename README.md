# Midstone 10: Feedback Loop and Model Improvement

Midstone 10 extends the SQL, policy-document RAG, and research-agent assistant with a reproducible evaluation and human-feedback workflow. The project runs against a local Ollama model, records benchmark evidence, compares runs, and documents failure-driven changes.

## Components

- **SQL assistant:** generates and validates read-only SQL against the sales database, then answers from query results.
- **RAG assistant:** retrieves passages from policy documents and answers with source citations and page metadata. Its FAISS index and chunk metadata are local runtime assets.
- **Research agent:** uses Ollama for tool selection and report generation, SerpAPI for Google search, and Wikipedia for additional research. Langfuse records and verifies evaluation traces.
- **Evaluation and feedback:** the 45-case test set, preserved baseline, actual after-run results, comparison utility, change note, and human feedback live under `eval/`.

## Requirements and setup

Use Python 3.10 or later, Git, and [Ollama](https://ollama.com/download). From PowerShell in the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
Copy-Item .env.example .env
```

Edit the local `.env` with your own settings. Never commit it or paste its values into logs or issues. The chat model configuration is local Ollama:

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.2:3b
```

Other settings used by the project:

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Sales database connection; defaults to `sqlite:///data/midstone2.db`. |
| `FAISS_INDEX_PATH`, `FAISS_CHUNKS_PATH` | Local FAISS vector index and chunk metadata paths. |
| `EMBED_MODEL` | Local sentence-transformer model used for policy retrieval. |
| `SERPAPI_API_KEY` | SerpAPI authentication for agent web searches. Needed for cases requiring search. |
| `REGISTER` | Participant/register value passed to agent tasks. Set locally when running the agent. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Langfuse project credentials. Required by the evaluation runner's trace preflight. |
| `LANGFUSE_HOST` | Langfuse endpoint; defaults to `https://cloud.langfuse.com`. |

The example file contains configuration names and placeholders only. Keep real credentials in `.env`; `.gitignore` excludes it.

## Local data and indexes

The SQLite database is built from the supplied CSV files and is ignored by Git:

```powershell
python -m src.build_database
python -m src.verify_database
```

The FAISS index and chunk metadata are also local and ignored. Build them from `data/docs/` with the active RAG module:

```powershell
python -m src.rag build
```

The configured embedding model must be available locally. The RAG query command is:

```powershell
python -m src.rag ask "How do I claim travel expenses?"
```

## Feedback and evaluation

Collect genuine participant ratings interactively and validate the JSONL file:

```powershell
python collect_feedback.py
python collect_feedback.py --validate
```

Each participant should review the displayed baseline response and submit their own case rating and comment. Do not manufacture participant identities or feedback.

Run the complete evaluation with the configured Ollama model and Langfuse credentials:

```powershell
python -m eval.eval_runner --out eval/after.json --test-set eval/test_set.json
```

This command writes a new evaluation result file. It requires the local assistants' data/index assets, configured integrations, and successful Langfuse trace verification. A run is marked complete only when its required trace checks succeed.

Compare a completed run with the preserved baseline:

```powershell
python compare.py eval/before.json eval/after.json
```

## Recorded evaluation results

The preserved Midstone 8 baseline scored **36/45 (80.0%)**. The completed Midstone 10 evaluation contains 45 cases and reports `evaluation_complete: true`; it scored **35/45 (77.8%)**, a net decrease of one correct case.

| Component | Baseline | Midstone 10 after run |
|---|---:|---:|
| SQL | 14/15 (93.3%) | 12/15 (80.0%) |
| RAG | 10/15 (66.7%) | 9/15 (60.0%) |
| Agent | 12/15 (80.0%) | 14/15 (93.3%) |
| **Overall** | **36/45 (80.0%)** | **35/45 (77.8%)** |

Fixed cases: `agent-03`, `agent-04`, `agent-09`. Regressed cases: `agent-05`, `rag-10`, `sql-10`, `sql-15`. Remaining failures: `agent-05`, `rag-02`, `rag-06`, `rag-10`, `rag-11`, `rag-12`, `rag-15`, `sql-10`, `sql-13`, `sql-15`. See `eval/change_note.md` for the failure analysis and implementation details. The lower overall result is reported as measured; no accuracy improvement is claimed.

## Tests

Run the test suite from the project root:

```powershell
python -m pytest -q
```

For only the evaluation runner and trace tests:

```powershell
python -m pytest -q tests/test_eval_runner.py
```

Tests that need a real database, FAISS index, Ollama service/model, or provider credentials require those local dependencies to be configured first. Unit tests mock external service behavior where appropriate.

## Submission files and privacy

The required evaluation artifacts are `eval/test_set.json`, `eval/before.json`, `eval/after.json`, `eval/feedback.jsonl`, and `eval/change_note.md`. The project also includes `compare.py`, `change_note_template.md`, source modules, prompts, tests, dependency configuration, and the non-secret `.env.example`.

Review participant feedback, sales/customer data, business documents containing personal details, and generated conversation artifacts for publication permission before pushing to a public repository. Do not commit `.env`, local databases, search caches, virtual environments, Python caches, or FAISS index files. `eval/midstone8_eval_runner_scaffold.py` and `eval/midstone8_report.md` are historical Midstone 8 artifacts, not the active Midstone 10 runner or results report.
