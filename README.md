# TicketPilot — Customer Support Triage Agent

Progression from single-tool calling (Week 1) to a multi-round autonomous triage agent (Week 2), grounded Policy RAG with citations (Week 3), and a production-ready FastAPI service with guardrails and ground-truth evaluation (Week 4), powered by the Groq Python SDK (`openai/gpt-oss-120b`).

## Project Architecture (Weeks 1–4)

- **Week 1 (`main.py`):** Single-turn tool calling (`lookup_order_status`) against a mock order store (`FAKE_ORDERS`).
- **Week 2 (`triage_agent.py`, `tickets.json`):** Multi-round autonomous ticket triage loop (`MAX_ROUNDS = 5`) with 4 tools (`classify_ticket_category`, `lookup_order_status`, `check_refund_eligibility`, `escalate_to_human`) and `--test-cap` safety verification.
- **Week 3 (`policies/`, `policy_rag.py`, `policy_cache.json`, `app.py`):** Local Policy RAG knowledge base with SHA-256 hash-keyed vector caching, cosine similarity retrieval (`search_policy_docs`), exact `chunk_id` citations (`Sources Cited:`), `--test-topk` comparison, and a Streamlit web dashboard (`app.py`).
- **Week 4 (`api.py`, `eval_tickets.json`, `evaluate.py`, `triage_logs.jsonl`):**
  - `triage_single_ticket(...)` returning a structured dict (`ticket_id`, `category`, `confidence`, `draft_reply`, `sources_cited`, `tools_used`, `tool_trace`, `escalated`, `guardrail_triggered`, `latency_ms`).
  - FastAPI service (`api.py`) with `GET /health`, `POST /triage`, and `POST /triage/batch`.
  - Ground-truth evaluation suite (`eval_tickets.json` + `evaluate.py`) with 12 test tickets.

## Setup & Installation

```powershell
# Activate virtual environment and install dependencies
.\venv\Scripts\python.exe -m pip install groq python-dotenv fastapi uvicorn streamlit
```

Ensure `.env` contains your `GROQ_API_KEY`.

## Running the FastAPI Server

```powershell
uvicorn api:app --reload
```

## Running the Streamlit Dashboard

```powershell
streamlit run app.py
```

## Running the CLI Agents

```powershell
# Week 1 single-turn agent
python main.py

# Week 2 multi-round triage agent
python triage_agent.py

# Week 3 Policy RAG top-k comparison
python policy_rag.py --test-topk
```

### Example Requests (PowerShell `Invoke-RestMethod`)

**0. `GET /health`:**
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" -Method Get
```

**1. `POST /triage` (Valid Ticket):**
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/triage" -Method Post -ContentType "application/json" -Body '{"ticket_id":"TKT-201","subject":"Order A123 status","body":"Where is my order A123?","order_id":"A123"}'
```

**2. `POST /triage/batch`:**
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/triage/batch" -Method Post -ContentType "application/json" -Body '{"tickets":[{"ticket_id":"B-1","subject":"Shipping fee","body":"How much is express shipping?"},{"ticket_id":"B-2","subject":"App crash","body":"500 error on checkout"}]}'
```

**3. Empty Input Validation (HTTP 422):**
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/triage" -Method Post -ContentType "application/json" -Body '{"subject":"   ","body":""}'
```

## Running Evaluation

```powershell
# Evaluate directly against triage_single_ticket
python evaluate.py

# Or evaluate against the running FastAPI server
python evaluate.py --api-url http://localhost:8000/triage
```

*(Note: Live evaluation accuracy depends on an active `venv` with `groq` and `GROQ_API_KEY` configured.)*

## Guardrails & Known Limitations

- **Loop Safety Cap (`MAX_ROUNDS = 5`):** Prevents infinite tool-calling loops and logs `[WARNING]` if hit.
- **Pydantic Input Validation:** Rejects blank/whitespace-only `subject` or `body` and empty batch lists with HTTP 422.
- **Confidence & Grounding Guardrail:** Automatically escalates to Tier-2 (`escalate_to_human`) if `confidence == "low"` or if policy keywords appear without calling `search_policy_docs`.
- **Safe Failure Handling:** Wraps Groq API and tool execution in `TriageExecutionError`, returning HTTP 502/504 instead of unhandled 500 tracebacks.
- **JSONL Audit Logging:** Appends `timestamp`, `ticket_id`, `category`, `tools_called`, `escalated`, `guardrail_triggered`, and `latency_ms` to `triage_logs.jsonl` (gitignored).
- **Known Limitations:** Uses an in-memory mock order store (`FAKE_ORDERS`) and local n-gram fallback embeddings when Ollama is offline.
