import json
import streamlit as st
from policy_rag import search_policy_docs
from triage_agent import MAX_ROUNDS, run_agent

st.set_page_config(page_title="TicketPilot — Support Triage & Policy RAG", layout="wide")
st.title("TicketPilot: Support Triage & Policy RAG Dashboard")

tab_triage, tab_policy = st.tabs(["Ticket Triage Agent", "Policy Knowledge Base Search"])

with tab_triage:
    st.subheader("Triage a Customer Support Ticket")
    with open("tickets.json", "r", encoding="utf-8") as f:
        tickets = json.load(f)

    ticket_options = {f"{t['ticket_id']} — {t['subject']}": t for t in tickets}
    selected_label = st.selectbox("Select a sample ticket", list(ticket_options.keys()))
    selected_ticket = ticket_options[selected_label]

    order_id = st.text_input("Order ID (optional)", value=selected_ticket.get("order_id") or "")
    subject = st.text_input("Subject", value=selected_ticket["subject"])
    body = st.text_area("Body", value=selected_ticket["body"], height=120)

    if st.button("Run Triage Agent", type="primary"):
        prompt = (
            f"Ticket ID: {selected_ticket['ticket_id']}\n"
            f"Customer Email: {selected_ticket['customer_email']}\n"
            f"Order ID: {order_id or None}\n"
            f"Subject: {subject}\n"
            f"Body: {body}"
        )
        with st.spinner("Running multi-round triage agent..."):
            outcome = run_agent(prompt, max_rounds=MAX_ROUNDS)

        st.markdown("### Agent Response")
        st.text(outcome["final_content"] or "(No final text returned)")

        if outcome["tool_calls"]:
            st.markdown("### Tool Calls & Retrieved Policy Chunks")
            for tc in outcome["tool_calls"]:
                with st.expander(f"Round {tc['round']}: {tc['tool']}({json.dumps(tc['args'])})"):
                    if tc["tool"] == "search_policy_docs" and "matches" in tc["result"]:
                        for m in tc["result"]["matches"]:
                            st.markdown(f"**{m['chunk_id']}** — Similarity Score: `{m['score']}`")
                            st.caption(m["text"])
                    else:
                        st.json(tc["result"])

with tab_policy:
    st.subheader("Search Company Policies (`search_policy_docs`)")
    query = st.text_input("Policy Question", placeholder="e.g., What is the restocking fee for opened electronics?")
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=5, value=3)

    if st.button("Search Policies") and query.strip():
        results = search_policy_docs(query.strip(), top_k=top_k)
        for match in results["matches"]:
            st.markdown(f"**{match['chunk_id']}** (`{match['source']}`) — Score: `{match['score']}`")
            st.write(match["text"])
            st.divider()
