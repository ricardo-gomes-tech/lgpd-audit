# LGPD Audit Agent

**An AI agent that audits company privacy policies against Brazil's LGPD — running 100% on local LLMs, with RAG, validated structured output and an evaluation suite.**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791) ![Ollama](https://img.shields.io/badge/LLM-Ollama%20(local)-black) ![License](https://img.shields.io/badge/license-MIT-green)

> Give it a privacy policy (URL, PDF or text). The agent reads it, retrieves the relevant passages for each item of an LGPD checklist, answers every question with **evidence quoted from the document**, flags inconsistencies, and produces a structured audit report — without sending a single byte to an external API.

The checklist and the report are in Portuguese. They check transparency and common good practice. They are not a legal opinion and do not exhaust LGPD duties. The same warning is printed at the top and the bottom of every report.

---

## Why this project

Most LLM demos stop at "chat with your PDF". Production agents need more than that:

- **Data that can't leave your infrastructure** → local models only (Ollama)
- **Answers you can trust** → every finding must cite the source passage, and outputs are schema-validated
- **Predictable behavior** → a deterministic orchestrator decides the flow; the LLM is only used where language understanding is needed
- **Measurable quality** → an evaluation suite with labeled policies, so prompt or model changes can be compared objectively

This repository is a compact, readable reference implementation of those ideas.

---

## Architecture

```mermaid
flowchart TD
    A[Privacy policy<br/>URL · PDF · text] --> B[Ingestion<br/>extract · clean · chunk]
    B --> C[(PostgreSQL + pgvector<br/>chunks + embeddings)]
    D[LGPD checklist<br/>YAML] --> E[Orchestrator<br/>custom, no framework]
    E -->|per question| F[Retriever<br/>hybrid: vector + keyword]
    F --> C
    F --> G[Local LLM<br/>Ollama]
    G --> H{Output validation<br/>Pydantic schema + evidence check}
    H -->|invalid| I[Retry with error context<br/>capped attempts]
    I --> G
    H -->|valid| J[Consistency check<br/>cross-question rules]
    J --> K[Audit report<br/>JSON · Markdown]
```

### How it works

1. **Ingestion** — extracts text from a URL (trafilatura), a digital PDF (pypdf) or raw text, normalizes it and splits it into overlapping chunks that do not mix sections.
2. **Indexing** — embeds each chunk with a local embedding model and stores it in PostgreSQL with `pgvector`, next to a generated Portuguese `tsvector`.
3. **Orchestration** — for each checklist item the loop is explicit: build the query, retrieve, generate, validate, then retry or finish. There is no agent framework.
4. **Validation** — the answer must match a Pydantic schema, and every quote must be found in the cited chunk. Invalid answers go back to the model with the exact error. After the attempts run out the item is `inconclusive`. The model is not allowed to choose that status, and its text is discarded.
5. **Consistency check** — four deterministic rules compare answers across questions and raise flags. See below.
6. **Report** — score per section, findings with evidence, flags, and the trace of each item (prompt, retrieved chunks, attempts, validation errors, latency) in the JSON.

### Answer statuses

| Status | Meaning |
|---|---|
| `compliant` | The passages meet the item guidance. |
| `partial` | The topic is present, but a relevant part of the guidance is missing. |
| `non_compliant` | The topic appears and does not meet the guidance. |
| `not_mentioned` | The topic is absent from the retrieved passages. |
| `inconclusive` | Set by the orchestrator when validation never passed. Excluded from the score. |

`not_mentioned` scores as 0, because silence fails a transparency item. `inconclusive` is an agent failure, so it stays out of the average.

Score = mean of concluded items, with compliant = 1, partial = 0.5, non_compliant or not_mentioned = 0.

### Retrieval

- Vector leg: the question plus the item's `search_hints`, embedded and ordered by cosine distance (`<=>`) on an HNSW index.
- Keyword leg: the hints joined by `OR` and passed to `websearch_to_tsquery('portuguese', ...)`, ranked with `ts_rank_cd` on a GIN index.
- Fusion: Reciprocal Rank Fusion, `score(d) = Σ 1 / (k + rank)`, with `k = 60`. Each leg contributes up to 20 ids; the fused list keeps 6.

### Evidence check

Quotes are compared after collapsing whitespace and case, including curly quotes. Accents are kept. A quote of at least 20 characters may pass on approximate match when the best window reaches a `SequenceMatcher` ratio of **0.92**. Shorter quotes must be exact. The quote has to sit in the cited chunk, not in a neighbor.

### Consistency rules

Keyword matching for these rules strips accents. The evidence check above does not.

1. `international_transfer_without_safeguard` — the transfer item is compliant or partial, the quote says data is transferred, and it names no safeguard (standard clauses, binding corporate rules, adequacy). A denial of transfer does not flag.
2. `rights_without_exercise_channel` — rights are listed, and the channel to exercise them is missing or insufficient.
3. `third_party_sharing_without_purpose` — the policy shares data with third parties and does not state a purpose.
4. `children_data_without_guardian_consent` — children's data is processed and no parent or guardian consent is mentioned.

### Retries and failures

`MAX_RETRIES` (default 2) is the number of extra attempts after the first call, so the default budget is 3 calls per item. A timeout spends one attempt. If Ollama cannot be reached, or the configured model is missing, the whole audit is marked `failed` with the error. An empty document is rejected before any model call. Scanned PDFs are rejected because they yield no text.

---

## Design decisions

| Decision | Why |
|---|---|
| **Local LLMs via Ollama** | Sensitive documents never leave the machine; zero per-token cost; any instruct model can be swapped via config. |
| **Custom orchestrator instead of an agent framework** | Full control over flow, prompts, retries and failure handling. Code handles what code can handle; the LLM only interprets language. |
| **pgvector in PostgreSQL** | One database for documents, metadata, embeddings and the audit trace. |
| **Hybrid search with RRF (k = 60)** | Vector recall and Portuguese keyword recall fail in different ways. A fixed fusion keeps the ranking inspectable. |
| **Evidence-grounded, schema-validated output** | LLM output is untrusted input. The Ollama `format` parameter receives the Pydantic JSON Schema. Quotes that are not in the cited chunk are rejected. |
| **"Inconclusive" over hallucination** | When retries are exhausted, the agent says it doesn't know instead of keeping the last model text. |
| **Deterministic consistency rules** | Cross-question contradictions are code, not another prompt. |
| **Evaluation suite** | Quality is measured, not assumed. Every change can be compared against labeled examples. |

---

## Tech stack

- **Python 3.12**, **FastAPI**, **Pydantic v2**, **Typer** (CLI)
- **PostgreSQL 16 + pgvector**, **SQLAlchemy 2** / **psycopg 3**, **Alembic**
- **Ollama** — chat model (default `qwen2.5:7b-instruct`) and embeddings (default `nomic-embed-text`, 768 dimensions), both configurable
- **Docker Compose** for Postgres and the API. Ollama stays on the host.
- **uv** for dependencies, **pytest** and **ruff** for the suite, plus `evals/run.py`

---

## Quickstart

**Requirements:** Docker, Docker Compose, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) running on the host.

```bash
# 1. Local models. They are not pulled by Compose.
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text

# 2. Install, configure, start Postgres and the API.
uv sync --extra dev
cp .env.example .env
make up
```

`make up` builds the app image and starts it. The container runs `alembic upgrade head` before Uvicorn. From the host, against the published Postgres port:

```bash
make migrate
make test
make lint
```

`make test` and `make lint` do not need Ollama.

### Audit from the host

`.env` points at `localhost` for both Postgres and Ollama, which matches this path.

```bash
uv run lgpd-audit run --text "Política de privacidade de exemplo. ..."
uv run lgpd-audit run --file ./politica.pdf
uv run lgpd-audit run --url "https://example.com/privacy-policy"
```

### Audit inside Compose

The app service overrides `DATABASE_URL` to the `db` host and `OLLAMA_BASE_URL` to `http://host.docker.internal:11434`.

```bash
docker compose exec app lgpd-audit run --url "https://example.com/privacy-policy"
```

The report is printed to the terminal and saved under `reports/` as `{audit_id}.json` and `{audit_id}.md`. Those files are gitignored.

### API

```bash
curl -X POST http://localhost:8000/audits \
  -H "Content-Type: application/json" \
  -d '{"text": "Texto da política de privacidade..."}'

curl http://localhost:8000/audits/{audit_id}
curl http://localhost:8000/health
```

`POST /audits` returns `202` with `audit_id` and `status: pending`. The checklist runs in a FastAPI `BackgroundTasks` job. Poll `GET /audits/{audit_id}` until `status` is `completed` or `failed`. JSON body accepts `url` or `text`. A file is sent as multipart field `file`.

Interactive docs at `http://localhost:8000/docs`.

### Make targets

| Target | What it does |
|---|---|
| `make up` | `docker compose up -d --build` |
| `make down` | `docker compose down` |
| `make migrate` | `alembic upgrade head` using the host `.env` |
| `make test` | `uv run pytest` |
| `make lint` | `ruff check` and `ruff format --check` |
| `make eval` | `uv run python evals/run.py` |

---

## Example output

Shape of one finding. This object is illustrative, not a measured audit.

```json
{
  "item_id": "rights.exercise",
  "question": "A política explica como o titular pode exercer esses direitos?",
  "status": "compliant",
  "confidence": "high",
  "answer": "Sim. O pedido é feito por e-mail ao encarregado, e a política informa o prazo de resposta.",
  "evidence": [
    {
      "chunk_id": 42,
      "quote": "Para exercer seus direitos, envie um e-mail para privacidade@auroradigital.example"
    }
  ],
  "attempts": 1
}
```

---

## Evaluation

`evals/dataset/` has three **fictional** policies written for this repo (a complete one, a partial one, a weak one) and `labels.yaml` with the expected status of every checklist item. They are not copies of real company policies.

```bash
make eval
```

The runner needs Postgres and Ollama. If either is down it exits with an error and writes no result file.

Per model and prompt version it records:

- **Accuracy** of `status` against the labels (micro average; `inconclusive` counts as a miss)
- **Evidence validity** — share of answers that include quotes whose text is found in the source policy. Answers with no quotes are left out of this ratio.
- **Inconclusive rate** and **average attempts**
- **Mean document latency** — mean, across policies, of the sum of item latencies

Results go to `evals/results/<chat-model>__<prompt-version>.json`. With the defaults that file is `qwen2.5_7b-instruct__v1.json`. The prompt version is `v1` (`app/llm/prompts/audit_v1.txt`).

---

## Results

No measured run is stored in this repository. `make eval` was not executed in the environment that prepared the code: PostgreSQL was not running and Ollama was not installed, so there are no accuracy, evidence, retry or latency figures to publish. Do not replace this section with estimated numbers.

Generate the file locally and paste only the `metrics` object from it:

```bash
make up
make migrate
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
make eval
```

That writes `evals/results/qwen2.5_7b-instruct__v1.json` when the defaults in `.env` are unchanged.

---

## Project structure

```
.
├── app/
│   ├── api/              # FastAPI: /health, POST /audits, GET /audits/{id}
│   ├── db/               # SQLAlchemy models and session
│   ├── ingestion/        # URL, PDF, text, cleaning, chunking, batched embeddings
│   ├── retrieval/        # vector search, Portuguese FTS, RRF
│   ├── llm/              # Ollama HTTP client and versioned prompts
│   ├── orchestrator/     # checklist loop, retries, consistency rules
│   ├── validation/       # Pydantic schema and evidence checker
│   ├── reports/          # JSON and Markdown
│   ├── cli.py
│   └── config.py
├── checklists/lgpd.yaml
├── evals/
│   ├── dataset/          # three fictional policies + labels.yaml
│   ├── run.py
│   └── results/          # gitignored JSON from make eval
├── migrations/
├── tests/
├── docker-compose.yml
├── Makefile
└── .env.example
```

---

## Limitations

- This is an **engineering reference project, not legal advice**. The checklist covers common LGPD transparency expectations and does not replace a review by a legal professional.
- Quality depends on the local model. Smaller models produce more `inconclusive` answers.
- Scanned PDFs (images) are not supported.
- The API background task runs in the same process. A restart while an audit is `running` leaves that row unfinished until something calls the runner again.

## Roadmap

- [ ] OCR for scanned PDFs
- [ ] Re-ranking step after retrieval
- [ ] Simple web UI to upload documents and browse reports
- [ ] Support for other checklists (e.g. GDPR) via YAML only

---

## Author

**Ricardo Gomes** — Senior AI Engineer & Full Stack Tech Lead
[LinkedIn](https://www.linkedin.com/in/ricardogomes-tech) · [GitHub](https://github.com/jobnow)

## License

MIT
