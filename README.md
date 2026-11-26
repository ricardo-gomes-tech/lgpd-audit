# 🛡️ LGPD Audit Agent

**An AI agent that audits company privacy policies against Brazil's LGPD — running 100% on local LLMs, with RAG, validated structured output and an evaluation suite.**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791) ![Ollama](https://img.shields.io/badge/LLM-Ollama%20(local)-black) ![License](https://img.shields.io/badge/license-MIT-green)

> Give it a privacy policy (URL, PDF or text). The agent reads it, retrieves the relevant passages for each item of an LGPD checklist, answers every question with **evidence quoted from the document**, flags inconsistencies, and produces a structured audit report — without sending a single byte to an external API.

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

1. **Ingestion** — extracts text from a URL, PDF or raw text, normalizes it and splits it into overlapping, section-aware chunks.
2. **Indexing** — embeds each chunk with a local embedding model and stores it in PostgreSQL with `pgvector`, next to the document metadata.
3. **Orchestration** — for each checklist item, the orchestrator builds a focused query, retrieves the top passages (vector + keyword search) and asks the LLM for a structured answer.
4. **Validation** — the answer must match a Pydantic schema *and* every quoted piece of evidence must exist verbatim in the retrieved chunks. Invalid answers are sent back to the model with the exact validation error, up to a fixed number of retries; after that the item is marked `inconclusive` instead of guessing.
5. **Consistency check** — deterministic rules compare answers across questions (e.g. the policy mentions international transfers but names no safeguard) and raise flags.
6. **Report** — a final score per checklist section, findings with evidence, flags and the full trace of each step.

---

## Design decisions

| Decision | Why |
|---|---|
| **Local LLMs via Ollama** | Sensitive documents never leave the machine; zero per-token cost; any instruct model can be swapped via config. |
| **Custom orchestrator instead of an agent framework** | Full control over flow, prompts, retries and failure handling. Code handles what code can handle; the LLM only interprets language. |
| **pgvector in PostgreSQL** | One database for documents, metadata and embeddings — no extra moving parts. |
| **Evidence-grounded, schema-validated output** | LLM output is treated as untrusted input. If the evidence can't be found in the source, the answer is rejected. |
| **"Inconclusive" over hallucination** | When retries are exhausted, the agent says it doesn't know instead of inventing an answer. |
| **Evaluation suite** | Quality is measured, not assumed. Every change can be compared against labeled examples. |

---

## Tech stack

- **Python 3.12**, **FastAPI**, **Pydantic v2**, **Typer** (CLI)
- **PostgreSQL 16 + pgvector**, **SQLAlchemy 2** / **psycopg 3**
- **Ollama** — chat model (default `qwen2.5:7b-instruct`) and embeddings (default `nomic-embed-text`), both configurable
- **Docker Compose** for the whole stack
- **pytest** for unit tests, plus a custom evaluation runner

---

## Quickstart

**Requirements:** Docker, Docker Compose and [Ollama](https://ollama.com) running locally.

```bash
# 1. Pull the local models
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text

# 2. Configure and start
cp .env.example .env
docker compose up -d

# 3. Audit a privacy policy
docker compose exec app lgpd-audit run --url "https://example.com/privacy-policy"
```

The report is printed to the terminal and saved to `reports/` as JSON and Markdown.

### API

```bash
curl -X POST http://localhost:8000/audits \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/privacy-policy"}'

curl http://localhost:8000/audits/{audit_id}
```

Interactive docs at `http://localhost:8000/docs`.

---

## Example output

```json
{
  "question_id": "rights.exercise",
  "question": "Does the policy explain how data subjects can exercise their rights?",
  "status": "compliant",
  "confidence": "high",
  "answer": "Yes. Requests can be sent by email to the data protection officer, who must reply within the stated period.",
  "evidence": [
    { "chunk_id": 42, "quote": "Para exercer seus direitos, envie uma solicitação para o encarregado pelo e-mail..." }
  ],
  "attempts": 1
}
```

---

## Evaluation

The `evals/` folder contains privacy policies with manually labeled expected answers for each checklist item.

```bash
make eval
```

The runner reports, per model and prompt version:

- **Accuracy** of `status` against the labels
- **Evidence validity** — share of answers whose quotes exist in the source
- **Inconclusive rate** and **average retries**
- **Latency** per document

Results are written to `evals/results/` so different models and prompt versions can be compared side by side.

---

## Project structure

```
.
├── app/
│   ├── ingestion/        # fetch, extract, clean, chunk
│   ├── retrieval/        # embeddings, pgvector + keyword search
│   ├── llm/              # Ollama client, prompts
│   ├── orchestrator/     # audit flow, retries, consistency rules
│   ├── validation/       # Pydantic schemas, evidence checker
│   ├── reports/          # JSON + Markdown rendering
│   ├── api/              # FastAPI routes
│   └── cli.py            # Typer CLI
├── checklists/
│   └── lgpd.yaml         # checklist items, grouped by section
├── evals/
│   ├── dataset/          # labeled privacy policies
│   ├── run.py
│   └── results/
├── migrations/
├── tests/
├── docker-compose.yml
├── Makefile
└── .env.example
```

---

## Limitations

- This is an **engineering reference project, not legal advice**. The checklist covers common LGPD transparency requirements and does not replace a review by a legal professional.
- Quality depends on the local model chosen; smaller models produce more `inconclusive` answers.
- Scanned PDFs (images) are not supported yet.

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
