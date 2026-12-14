import argparse
import json
import urllib.request
from triage_agent import triage_single_ticket


def _call_api(api_url: str, ticket: dict) -> dict:
    payload = json.dumps(
        {
            "ticket_id": ticket["ticket_id"],
            "subject": ticket["subject"],
            "body": ticket["body"],
            "order_id": ticket.get("order_id"),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _topic_in_result(topic: str, result: dict) -> bool:
    for src in result.get("sources_cited", []):
        if topic in src:
            return True
    for tc in result.get("tool_trace", []):
        if tc.get("tool") == "search_policy_docs":
            for m in tc.get("result", {}).get("matches", []):
                if topic in m.get("source", "") or topic in m.get("chunk_id", ""):
                    return True
    return False


def run_evaluation(eval_path: str = "eval_tickets.json", api_url: str | None = None) -> None:
    with open(eval_path, "r", encoding="utf-8") as f:
        tickets = json.load(f)

    passed = 0
    total = len(tickets)

    for ticket in tickets:
        tid = ticket["ticket_id"]
        if api_url:
            result = _call_api(api_url, ticket)
        else:
            result = triage_single_ticket(
                ticket_id=tid,
                subject=ticket["subject"],
                body=ticket["body"],
                order_id=ticket.get("order_id"),
            )

        failures = []
        exp_cat = ticket["expected_category"]
        if result.get("category") != exp_cat:
            failures.append(f"category expected '{exp_cat}', got '{result.get('category')}'")

        exp_topic = ticket.get("expected_policy_topic")
        if exp_topic and not _topic_in_result(exp_topic, result):
            failures.append(f"policy topic '{exp_topic}' not found in sources_cited/tool_trace")

        exp_esc = ticket.get("expect_escalated", False)
        if exp_esc and not result.get("escalated"):
            failures.append("expected escalated=True, got False")

        if failures:
            print(f"[FAIL] {tid}: {'; '.join(failures)}")
        else:
            passed += 1
            print(f"[PASS] {tid}: category={result.get('category')}, escalated={result.get('escalated')}")

    accuracy = (passed / total * 100.0) if total else 0.0
    print(f"\n=== EVALUATION SUMMARY ===")
    print(f"Passed: {passed}/{total} ({accuracy:.1f}% accuracy)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TicketPilot triage accuracy.")
    parser.add_argument(
        "--api-url",
        default=None,
        help="Optional POST /triage endpoint URL (e.g., http://localhost:8000/triage).",
    )
    args = parser.parse_args()
    run_evaluation(api_url=args.api_url)
