import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from triage_agent import TriageExecutionError, triage_single_ticket

app = FastAPI(title="TicketPilot Triage API", version="1.0.0")


class TicketRequest(BaseModel):
    ticket_id: str = "TKT-API"
    subject: str
    body: str
    order_id: str | None = None
    customer_email: str | None = None

    @field_validator("subject", "body")
    @classmethod
    def must_not_be_blank(cls, value: str, info) -> str:
        if not value or not value.strip():
            raise ValueError(f"'{info.field_name}' must not be empty or whitespace-only.")
        return value.strip()


class BatchTicketRequest(BaseModel):
    tickets: list[TicketRequest] = Field(..., min_length=1)

    @field_validator("tickets")
    @classmethod
    def must_not_be_empty(cls, value: list[TicketRequest]) -> list[TicketRequest]:
        if not value:
            raise ValueError("'tickets' list must contain at least one ticket.")
        return value


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "service": "TicketPilot Triage API"}


@app.post("/triage")
def triage_ticket(payload: TicketRequest) -> dict:
    try:
        result = triage_single_ticket(
            ticket_id=payload.ticket_id,
            subject=payload.subject,
            body=payload.body,
            order_id=payload.order_id,
            customer_email=payload.customer_email,
        )
    except TriageExecutionError as exc:
        msg = str(exc).lower()
        status_code = 504 if "timeout" in msg or "timed out" in msg else 502
        raise HTTPException(
            status_code=status_code,
            detail={"error": "Upstream triage execution failed", "message": str(exc)},
        ) from exc

    return {
        "ticket_id": result["ticket_id"],
        "category": result["category"],
        "confidence": result["confidence"],
        "draft_reply": result["draft_reply"],
        "sources_cited": result["sources_cited"],
        "tools_used": result["tools_used"],
        "escalated": result["escalated"],
        "guardrail_triggered": result["guardrail_triggered"],
        "latency_ms": result["latency_ms"],
    }


@app.post("/triage/batch")
def triage_batch(payload: BatchTicketRequest) -> dict:
    start = time.perf_counter()
    results = []
    for ticket in payload.tickets:
        try:
            res = triage_single_ticket(
                ticket_id=ticket.ticket_id,
                subject=ticket.subject,
                body=ticket.body,
                order_id=ticket.order_id,
                customer_email=ticket.customer_email,
            )
            results.append(res)
        except TriageExecutionError as exc:
            msg = str(exc).lower()
            status_code = 504 if "timeout" in msg or "timed out" in msg else 502
            raise HTTPException(
                status_code=status_code,
                detail={"error": "Upstream batch triage execution failed", "ticket_id": ticket.ticket_id, "message": str(exc)},
            ) from exc

    total_latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "count": len(results),
        "total_latency_ms": total_latency_ms,
        "results": results,
    }
