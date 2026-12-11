# TicketPilot — Customer Support Triage Agent

Progression from single-tool calling (Week 1) to a multi-round autonomous triage agent (Week 2) and grounded Policy RAG with citations (Week 3), powered by the Groq Python SDK (`openai/gpt-oss-120b`).

## Overview

- **Week 1 (`main.py`):** Single-turn tool calling (`lookup_order_status`) against a mock order store (`FAKE_ORDERS`).
- **Week 2 (`triage_agent.py`, `tickets.json`):** Multi-round autonomous ticket triage loop (`MAX_ROUNDS = 5`) with 4 tools (`classify_ticket_category`, `lookup_order_status`, `check_refund_eligibility`, `escalate_to_human`) and `--test-cap` safety verification.
- **Week 3 (`policies/`, `policy_rag.py`, `policy_cache.json`, `app.py`):** Local Policy RAG knowledge base with SHA-256 hash-keyed vector caching, cosine similarity retrieval (`search_policy_docs`), exact `chunk_id` citations (`Sources Cited:`), `"cannot confirm"` hallucination guardrail for out-of-scope policies, `--test-topk` comparison, and a Streamlit web dashboard (`app.py`).

## Architecture

### Policy Knowledge Base (`policies/`)
- `refund_policy.txt` — 7-day return window, unopened/original packaging requirement, 10% restocking fee on opened non-defective electronics, 3–5 business day processing, non-refundable digital gift cards.
- `shipping_policy.txt` — Standard (3–5 business days, free over ₹999 / ₹79 otherwise) and Express (1–2 business days, ₹199 flat fee) tiers, 2:00 PM IST same-day dispatch cut-off, BlueDart/Delhivery/DTDC couriers.
- `cancellation_policy.txt` — Free cancellation while `Processing`; no self-service cancellation once `Shipped` or `Out for Delivery`.
- `escalation_policy.txt` — Mandatory Tier-2 human escalation within 4 hours for legal threats, chargebacks/wire disputes, missing orders, or damaged high-value items (> ₹10,000).
- `warranty_policy.txt` — 6-month replacement warranty for manufacturing defects; excludes physical/water damage; requires photo proof within 48 hours.

### RAG Pipeline (`policy_rag.py` & `policy_cache.json`)
- `chunk_text`: Splits policy documents into word-bounded chunks (`chunk_size=250`, `overlap=40`) with IDs like `refund_policy.txt#chunk_0`.
- `get_embedding`: Uses local Ollama (`nomic-embed-text:latest` at `http://localhost:11434/api/embeddings`) with an automatic deterministic local n-gram vector fallback when offline.
- **SHA-256 Vector Cache (`policy_cache.json`):** Only embeds new or modified chunks and logs `[RAG Cache] Loaded X cached chunks, embedded Y new chunks.`
- `search_policy_docs(query, top_k=3)`: Computes cosine similarity across all cached chunks and returns ranked matches with `chunk_id`, `source`, `score`, and `text`.

### Triage Agent (`triage_agent.py`)
- **Tools:** `classify_ticket_category`, `lookup_order_status`, `check_refund_eligibility`, `escalate_to_human`, and `search_policy_docs`.
- **Multi-Round Loop & Safety Cap:** Iterates up to `MAX_ROUNDS = 5`, logging `[WARNING]` if the cap is reached.
- **Hallucination Guardrail:** If `search_policy_docs` returns no relevant rule (e.g., international customs duties or price-matching), the agent states it cannot confirm the policy from current company documents and escalates for human follow-up.

## Setup & Run Commands

```powershell
# 1. Index policies and verify SHA-256 cache
python policy_rag.py

# 2. Run the multi-round triage agent on all tickets
python triage_agent.py

# 3. Verify the safety cap (max_rounds=3)
python triage_agent.py --test-cap

# 4. Compare top_k=1 vs top_k=3 on tricky tickets
python triage_agent.py --test-topk

# 5. Launch the Streamlit web dashboard
streamlit run app.py
```
