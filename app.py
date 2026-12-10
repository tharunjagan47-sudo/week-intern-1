import os
import json
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)
client = Groq()

MODEL_ID = "openai/gpt-oss-120b"
MAX_ROUNDS = 5

FAKE_ORDERS = {
    "A123": {"status": "Shipped", "carrier": "BlueDart", "eta": "Tomorrow by 6 PM", "days_since_order": 2},
    "B456": {"status": "Processing", "carrier": "Pending", "eta": "In 3-4 days", "days_since_order": 4},
    "C789": {"status": "Delivered", "carrier": "Delhivery", "delivered_on": "2026-12-05", "days_since_order": 9},
    "D101": {"status": "Cancelled", "reason": "Customer requested cancellation", "days_since_order": 1},
    "E202": {"status": "Out for Delivery", "carrier": "DTDC", "eta": "Today by 8 PM", "days_since_order": 3},
}

def lookup_order_status(order_id: str) -> dict:
    oid = order_id.strip().upper()
    order = FAKE_ORDERS.get(oid)
    return {"order_id": oid, **order} if order else {"error": f"Order ID '{oid}' not found."}

def classify_ticket_category(text: str) -> dict:
    t = text.lower()
    if any(k in t for k in ["refund", "charge", "charged", "billing", "invoice", "receipt", "payment", "money back", "wire"]):
        cat = "billing"
    elif any(k in t for k in ["ship", "shipping", "package", "tracking", "delivery", "delivered", "arrive", "carrier", "order"]):
        cat = "shipping"
    elif any(k in t for k in ["bug", "crash", "error", "freeze", "freezes", "broken", "blank page", "500", "app"]):
        cat = "bug"
    else:
        cat = "other"
    return {"suggested_category": cat}

def check_refund_eligibility(order_id: str) -> dict:
    oid = order_id.strip().upper()
    order = FAKE_ORDERS.get(oid)
    if not order:
        return {"order_id": oid, "eligible": False, "reason": "Order ID not found."}
    status = order["status"]
    if status == "Cancelled":
        return {"order_id": oid, "eligible": True, "reason": "Cancelled orders qualify for a full refund in 3-5 business days."}
    if status in {"Processing", "Shipped", "Out for Delivery"}:
        return {"order_id": oid, "eligible": True, "reason": f"Order is '{status}'; eligible once intercepted or returned."}
    if status == "Delivered":
        if order.get("days_since_order", 99) <= 7:
            return {"order_id": oid, "eligible": True, "reason": "Within 7-day return window."}
        return {"order_id": oid, "eligible": False, "reason": "Delivered over 7 days ago; outside 7-day return window."}
    return {"order_id": oid, "eligible": False, "reason": "Manual billing review required."}

def escalate_to_human(reason: str) -> dict:
    return {"escalated": True, "queue": "Tier-2 Human Support", "reason": reason}

TOOLS_MAP = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}

TOOLS = [
    {"type": "function", "function": {"name": "classify_ticket_category", "description": "Classify ticket into billing, shipping, bug, or other.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "lookup_order_status", "description": "Check shipping status, carrier, and ETA for an order ID.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "check_refund_eligibility", "description": "Verify refund policy eligibility for an order ID.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "escalate_to_human", "description": "Escalate legal threats, unknown orders, or uncertain tickets to a human.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]

SYSTEM_PROMPT = """You are a Support Ticket Triage Agent.
1. Always call classify_ticket_category first.
2. If an order ID exists, call lookup_order_status.
3. For refund, return, or cancellation queries, call BOTH lookup_order_status and check_refund_eligibility. Do NOT call check_refund_eligibility for simple invoice requests.
4. Call escalate_to_human for legal threats, wire transfers, or unknown order IDs.
5. Output clearly:
Category: <billing | shipping | bug | other>
Draft Reply: <concise, accurate reply>"""

def run_triage(subject: str, body: str, order_id: str, max_rounds: int = MAX_ROUNDS):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Subject: {subject}\nBody: {body}\nOrder ID: {order_id or 'None'}"},
    ]
    trace = []
    rounds = 0
    while rounds < max_rounds:
        rounds += 1
        res = client.chat.completions.create(model=MODEL_ID, messages=messages, tools=TOOLS, tool_choice="auto")
        msg = res.choices[0].message
        if not msg.tool_calls:
            return {"trace": trace, "rounds": rounds, "cap_hit": False, "output": msg.content}
        messages.append(msg)
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = TOOLS_MAP[tc.function.name](**args)
            trace.append({"round": rounds, "tool": tc.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.function.name, "content": json.dumps(result)})
    return {"trace": trace, "rounds": rounds, "cap_hit": True, "output": "Category: other\nDraft Reply: [WARNING] Safety cap reached; escalated to human agent."}

st.set_page_config(page_title="Support Ticket Triage Agent", layout="wide")
st.title("Support Ticket Triage Agent (Week 2)")
st.caption("Multi-round LLM tool-calling agent powered by Groq (openai/gpt-oss-120b)")

tickets = []
if os.path.exists("tickets.json"):
    with open("tickets.json", "r", encoding="utf-8") as f:
        tickets = json.load(f)

mode = st.radio("Input Mode", ["Select from tickets.json", "Custom Ticket"], horizontal=True)

if mode == "Select from tickets.json" and tickets:
    options = {f"{t.get('ticket_id', i)} — {t['subject']}": t for i, t in enumerate(tickets)}
    chosen = options[st.selectbox("Choose a sample ticket", list(options.keys()))]
    subject = st.text_input("Subject", chosen["subject"])
    body = st.text_area("Body", chosen["body"], height=100)
    order_id = st.text_input("Order ID", chosen.get("order_id") or "")
else:
    subject = st.text_input("Subject", "Want refund for cancelled order")
    body = st.text_area("Body", "Order D101 was cancelled yesterday. Can I get my refund?", height=100)
    order_id = st.text_input("Order ID", "D101")

if st.button("Run Triage Agent", type="primary"):
    with st.spinner("Agent reasoning & calling tools..."):
        res = run_triage(subject, body, order_id)
    st.subheader("1. Agent Output")
    st.info(res["output"])
    st.subheader(f"2. Multi-Round Tool Trace ({len(res['trace'])} tool calls across {res['rounds']} rounds)")
    for step in res["trace"]:
        with st.expander(f"Round {step['round']}: {step['tool']}({json.dumps(step['args'])})", expanded=True):
            st.json(step["result"])
