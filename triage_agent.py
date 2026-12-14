import argparse
import json
import re
import time
from datetime import datetime, timezone
from dotenv import load_dotenv
from groq import Groq
from policy_rag import search_policy_docs

load_dotenv(override=True)
client = Groq()

MODEL_ID = "openai/gpt-oss-120b"
MAX_ROUNDS = 5
LOG_PATH = "triage_logs.jsonl"
POLICY_KEYWORDS = ("refund", "return", "shipping", "delivery fee", "cancel", "warranty", "policy")


class TriageExecutionError(Exception):
    """Raised when the triage agent encounters an API or tool execution failure."""

FAKE_ORDERS = {
    "A123": {"status": "Shipped", "carrier": "BlueDart", "eta": "Tomorrow by 6 PM"},
    "B456": {"status": "Processing", "carrier": "Pending", "eta": "In 3-4 days"},
    "C789": {"status": "Delivered", "carrier": "Delhivery", "days_since_delivery": 9},
    "D101": {"status": "Cancelled", "reason": "Customer requested cancellation"},
    "E202": {"status": "Out for Delivery", "carrier": "DTDC", "eta": "Today by 8 PM"},
}


def classify_ticket_category(text: str) -> dict:
    """Keyword-based classifier returning billing, shipping, bug, or other."""
    lowered = text.lower()
    if any(kw in lowered for kw in ("invoice", "gst", "charge", "charged", "double", "billing", "refund", "payment")):
        category = "billing"
    elif any(kw in lowered for kw in ("ship", "shipping", "tracking", "delivery", "courier", "order", "cancel")):
        category = "shipping"
    elif any(kw in lowered for kw in ("error", "500", "bug", "broken", "404", "crash", "password reset", "freeze")):
        category = "bug"
    else:
        category = "other"
    return {"category": category}


def lookup_order_status(order_id: str) -> dict:
    """Returns order status, carrier, and ETA or an error if not found."""
    normalized_id = order_id.strip().upper()
    order = FAKE_ORDERS.get(normalized_id)
    if order:
        return {"order_id": normalized_id, **order}
    return {"error": f"Order ID '{order_id}' not found in our system."}


def check_refund_eligibility(order_id: str) -> dict:
    """Checks refund rules based on order status and 7-day delivery window."""
    normalized_id = order_id.strip().upper()
    order = FAKE_ORDERS.get(normalized_id)
    if not order:
        return {"order_id": normalized_id, "eligible": False, "reason": "Order ID not found."}

    status = order["status"]
    if status == "Cancelled":
        return {"order_id": normalized_id, "eligible": False, "reason": "Order is already cancelled."}
    if status in ("Processing", "Shipped", "Out for Delivery"):
        return {
            "order_id": normalized_id,
            "eligible": True,
            "reason": f"Order is currently '{status}' and not yet delivered; eligible for cancellation/refund.",
        }
    if status == "Delivered":
        days = order.get("days_since_delivery", 0)
        if days <= 7:
            return {
                "order_id": normalized_id,
                "eligible": True,
                "reason": f"Delivered {days} days ago (within the 7-day refund window).",
            }
        return {
            "order_id": normalized_id,
            "eligible": False,
            "reason": f"Delivered {days} days ago, which exceeds the 7-day refund window.",
        }

    return {"order_id": normalized_id, "eligible": False, "reason": f"Unhandled order status: {status}"}


def escalate_to_human(reason: str) -> dict:
    """Flags legal threats, unknown orders, or uncertain tickets for Tier-2 human review."""
    return {"escalated": True, "tier": "Tier-2", "reason": reason}


TOOL_REGISTRY = {
    "classify_ticket_category": classify_ticket_category,
    "lookup_order_status": lookup_order_status,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "classify_ticket_category",
            "description": "Classify a customer support ticket into billing, shipping, bug, or other.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The combined subject and body text of the support ticket.",
                    }
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Retrieve the current shipping status, carrier, and ETA for a given customer order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The unique alphanumeric order identifier (e.g., A123, B456).",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether an order is eligible for a refund or cancellation based on status and the 7-day delivery window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The unique alphanumeric order identifier (e.g., C789, D101).",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Flag legal threats, unknown orders, or uncertain tickets for Tier-2 human review.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Clear explanation of why this ticket requires Tier-2 human review.",
                    }
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy_docs",
            "description": "Search company policy documents (refund, shipping, cancellation, escalation, warranty) for relevant rules and chunk citations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The policy question or topic to search for.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top matching policy chunks to return (default 3).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are a customer support triage agent. Follow these rules strictly:
1. Classify every ticket first using classify_ticket_category.
2. Whenever an order ID is present, check its status using lookup_order_status.
3. For any refund, return, or cancellation query with an order ID, ALWAYS call BOTH lookup_order_status and check_refund_eligibility before answering.
4. Call search_policy_docs before drafting any reply that mentions a refund window, restocking fee, shipping timeline/fee, cancellation rule, warranty, or escalation SLA.
5. Every policy claim in Draft Reply: MUST cite the exact retrieved chunk_id (e.g., refund_policy.txt#chunk_0).
6. Strict grounding rule: If search_policy_docs returns no relevant rule covering the customer's policy question (for example, international customs duties, price-matching, or loyalty points), state clearly that you cannot confirm that policy from current company documents and escalate or offer human follow-up—never invent a rule.
7. Escalate legal threats, unauthorized wire-transfer disputes, missing/unknown orders, or uncertain cases to Tier-2 human review using escalate_to_human.
8. Once all necessary tools have been called, respond in this exact format:
Category: <category>
Confidence: <high | medium | low>
Sources Cited: <comma-separated chunk_id(s), or None>
Draft Reply: <concise, helpful reply to the customer>"""


def run_agent(user_prompt: str, max_rounds: int = MAX_ROUNDS, system_prompt: str = SYSTEM_PROMPT) -> dict:
    """Run a multi-round tool-calling loop with a safety cap on rounds."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    tool_calls_made = []
    escalated = False
    final_content = ""
    hit_cap = False

    for round_idx in range(1, max_rounds + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_ID,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except Exception as exc:
            raise TriageExecutionError(f"Groq API call failed in round {round_idx}: {exc}") from exc

        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        messages.append(
            {
                "role": "assistant",
                "content": response_message.content or "",
                **(
                    {
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ]
                    }
                    if tool_calls
                    else {}
                ),
            }
        )

        if not tool_calls:
            final_content = response_message.content or ""
            break

        for tc in tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments or "{}")
                fn = TOOL_REGISTRY.get(fn_name)
                if fn is None:
                    result = {"error": f"Unknown tool: {fn_name}"}
                else:
                    result = fn(**fn_args)
            except Exception as exc:
                raise TriageExecutionError(f"Tool '{fn_name}' execution failed in round {round_idx}: {exc}") from exc

            if fn_name == "escalate_to_human":
                escalated = True

            tool_calls_made.append({"round": round_idx, "tool": fn_name, "args": fn_args, "result": result})
            print(f"  [Round {round_idx}] Tool: {fn_name}({json.dumps(fn_args)}) -> {json.dumps(result)}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": fn_name,
                    "content": json.dumps(result),
                }
            )
    else:
        hit_cap = True
        print(f"[WARNING] Safety cap reached (MAX_ROUNDS={max_rounds}). Stopping agent loop cleanly.")

    return {
        "final_content": final_content,
        "tool_calls": tool_calls_made,
        "escalated": escalated,
        "hit_cap": hit_cap,
    }


def _parse_agent_response(content: str) -> dict:
    """Extract Category, Confidence, Sources Cited, and Draft Reply from model output."""
    category = "other"
    confidence = "medium"
    sources_cited: list[str] = []
    draft_reply = content.strip()

    cat_match = re.search(r"^Category:\s*(.+)$", content, re.MULTILINE | re.IGNORECASE)
    if cat_match:
        category = cat_match.group(1).strip().lower()

    conf_match = re.search(r"^Confidence:\s*(high|medium|low)\b", content, re.MULTILINE | re.IGNORECASE)
    if conf_match:
        confidence = conf_match.group(1).strip().lower()

    src_match = re.search(r"^Sources Cited:\s*(.+)$", content, re.MULTILINE | re.IGNORECASE)
    if src_match:
        raw_src = src_match.group(1).strip()
        if raw_src.lower() not in ("none", "n/a", "-", ""):
            sources_cited = [s.strip() for s in raw_src.split(",") if s.strip()]

    reply_match = re.search(r"^Draft Reply:\s*(.+)", content, re.MULTILINE | re.DOTALL | re.IGNORECASE)
    if reply_match:
        draft_reply = reply_match.group(1).strip()

    return {
        "category": category,
        "confidence": confidence,
        "sources_cited": sources_cited,
        "draft_reply": draft_reply,
    }


def _append_triage_log(entry: dict, log_path: str = LOG_PATH) -> None:
    """Append a single JSONL record for each completed triage."""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def triage_single_ticket(
    ticket_id: str,
    subject: str,
    body: str,
    order_id: str | None = None,
    customer_email: str | None = None,
) -> dict:
    """Triage a single ticket with guardrails, structured output, and JSONL logging."""
    start_time = time.perf_counter()
    prompt = (
        f"Ticket ID: {ticket_id}\n"
        f"Customer Email: {customer_email or 'unknown'}\n"
        f"Order ID: {order_id}\n"
        f"Subject: {subject}\n"
        f"Body: {body}"
    )

    outcome = run_agent(prompt, max_rounds=MAX_ROUNDS)
    parsed = _parse_agent_response(outcome["final_content"])
    tool_trace = outcome["tool_calls"]
    tools_used = [tc["tool"] for tc in tool_trace]
    escalated = outcome["escalated"]
    guardrail_triggered: str | None = None
    draft_reply = parsed["draft_reply"]

    combined_text = f"{subject} {body}".lower()
    has_policy_keyword = any(kw in combined_text for kw in POLICY_KEYWORDS)
    called_rag = "search_policy_docs" in tools_used

    if parsed["confidence"] == "low":
        guardrail_triggered = "low_confidence"
    elif has_policy_keyword and not called_rag:
        guardrail_triggered = "missing_policy_retrieval"

    if guardrail_triggered is not None:
        reason = (
            f"Guardrail '{guardrail_triggered}' triggered for {ticket_id}: "
            f"confidence={parsed['confidence']}, called_rag={called_rag}."
        )
        esc_result = escalate_to_human(reason)
        tool_trace.append(
            {"round": len(tool_trace) + 1, "tool": "escalate_to_human", "args": {"reason": reason}, "result": esc_result}
        )
        tools_used.append("escalate_to_human")
        escalated = True
        draft_reply = (
            "Thank you for reaching out. We have escalated your request to our Tier-2 "
            "support team for a thorough review, and a specialist will follow up with you shortly."
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    _append_triage_log(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ticket_id": ticket_id,
            "category": parsed["category"],
            "tools_called": tools_used,
            "escalated": escalated,
            "guardrail_triggered": guardrail_triggered,
            "latency_ms": latency_ms,
        }
    )

    return {
        "ticket_id": ticket_id,
        "category": parsed["category"],
        "confidence": parsed["confidence"],
        "draft_reply": draft_reply,
        "sources_cited": parsed["sources_cited"],
        "tools_used": tools_used,
        "tool_trace": tool_trace,
        "escalated": escalated,
        "guardrail_triggered": guardrail_triggered,
        "latency_ms": latency_ms,
    }


def process_tickets(tickets_path: str = "tickets.json") -> None:
    """Process all tickets in tickets.json and print a final summary."""
    with open(tickets_path, "r", encoding="utf-8") as f:
        tickets = json.load(f)

    multi_tool_tickets = []
    escalated_tickets = []

    for ticket in tickets:
        ticket_id = ticket["ticket_id"]
        print(f"\n=== Processing {ticket_id} ({ticket['customer_email']}) ===")
        print(f"Subject: {ticket['subject']}")
        result = triage_single_ticket(
            ticket_id=ticket_id,
            subject=ticket["subject"],
            body=ticket["body"],
            order_id=ticket.get("order_id"),
            customer_email=ticket.get("customer_email"),
        )

        if len(result["tools_used"]) > 1:
            multi_tool_tickets.append((ticket_id, result["tools_used"]))
        if result["escalated"]:
            escalated_tickets.append(ticket_id)

        print(f"Category: {result['category']} | Confidence: {result['confidence']} | Guardrail: {result['guardrail_triggered']}")
        print(f"Sources Cited: {', '.join(result['sources_cited']) if result['sources_cited'] else 'None'}")
        print(f"Draft Reply: {result['draft_reply']}")

    print("\n=== TRIAGE SUMMARY ===")
    print(f"Total tickets processed: {len(tickets)}")
    print(f"Multi-tool tickets ({len(multi_tool_tickets)}):")
    for tid, tools_used in multi_tool_tickets:
        print(f"  - {tid}: {', '.join(tools_used)}")
    print(f"Human escalations ({len(escalated_tickets)}): {', '.join(escalated_tickets) if escalated_tickets else 'None'}")


def run_cap_test() -> None:
    """Verify the safety cap stops a deliberately looping prompt cleanly."""
    print("=== Running Safety Cap Test (max_rounds=3) ===")
    looping_system_prompt = (
        "You are testing a loop safety cap. On every turn, you MUST call "
        "classify_ticket_category with the text 'loop test' and NEVER return a final text response."
    )
    outcome = run_agent(
        "Keep calling classify_ticket_category on every turn.",
        max_rounds=3,
        system_prompt=looping_system_prompt,
    )
    print(f"Cap test finished. hit_cap={outcome['hit_cap']}, tool_calls={len(outcome['tool_calls'])}")


def run_topk_test() -> None:
    """Compare top_k=1 vs top_k=3 retrieved chunks and replies on 3 tricky tickets."""
    tricky_tickets = [
        {
            "ticket_id": "TRICKY-1",
            "subject": "Cancel shipped order A123 or get a refund?",
            "body": "My order A123 already shipped, can I cancel it now or do I have to return it? Also is there a restocking fee?",
            "order_id": "A123",
        },
        {
            "ticket_id": "TRICKY-2",
            "subject": "Damaged item in C789 delivered 9 days ago",
            "body": "My order C789 arrived 9 days ago and has a manufacturing defect. Can I get a refund or a warranty replacement?",
            "order_id": "C789",
        },
        {
            "ticket_id": "TRICKY-3",
            "subject": "International customs duties to Germany",
            "body": "Are international customs duties and import VAT included at checkout?",
            "order_id": None,
        },
    ]

    print("=== Running top_k=1 vs top_k=3 Comparison ===")
    for t in tricky_tickets:
        query = f"{t['subject']} {t['body']}"
        print(f"\n--- {t['ticket_id']}: {t['subject']} ---")
        for k in (1, 3):
            res = search_policy_docs(query, top_k=k)
            chunks = [f"{m['chunk_id']} ({m['score']})" for m in res["matches"]]
            print(f"  [top_k={k}] Retrieved: {', '.join(chunks)}")
            prompt = (
                f"Ticket ID: {t['ticket_id']}\n"
                f"Order ID: {t['order_id']}\n"
                f"Subject: {t['subject']}\n"
                f"Body: {t['body']}\n"
                f"(Note: When calling search_policy_docs, use top_k={k}.)"
            )
            outcome = run_agent(prompt, max_rounds=MAX_ROUNDS)
            print(f"  [top_k={k}] Reply:\n{outcome['final_content']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer support triage agent.")
    parser.add_argument(
        "--test-cap",
        action="store_true",
        help="Run a deliberately looping test prompt with max_rounds=3 to verify the safety cap.",
    )
    parser.add_argument(
        "--test-topk",
        action="store_true",
        help="Compare top_k=1 vs top_k=3 retrieved chunks and replies on 3 tricky tickets.",
    )
    args = parser.parse_args()

    if args.test_cap:
        run_cap_test()
    elif args.test_topk:
        run_topk_test()
    else:
        process_tickets("tickets.json")
