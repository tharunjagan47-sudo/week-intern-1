import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)
client = Groq()

FAKE_ORDERS = {
    "A123": {"status": "Shipped", "carrier": "BlueDart", "eta": "Tomorrow by 6 PM"},
    "B456": {"status": "Processing", "carrier": "Pending", "eta": "In 3-4 days"},
    "C789": {"status": "Delivered", "carrier": "Delhivery", "delivered_on": "2026-12-05"},
    "D101": {"status": "Cancelled", "reason": "Customer requested cancellation"},
    "E202": {"status": "Out for Delivery", "carrier": "DTDC", "eta": "Today by 8 PM"},
}

def lookup_order_status(order_id: str) -> dict:
    order = FAKE_ORDERS.get(order_id.upper())
    if order:
        return {"order_id": order_id.upper(), **order}
    return {"error": f"Order ID '{order_id}' not found in our system."}

tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Retrieves the current shipping status, carrier, and ETA for a given customer order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The unique alphanumeric order identifier (e.g., A123, B456)."
                    }
                },
                "required": ["order_id"],
            },
        },
    }
]

MODEL_ID = "openai/gpt-oss-120b"
messages = [{"role": "user", "content": "What's the status of order A123?"}]

response = client.chat.completions.create(
    model=MODEL_ID,
    messages=messages,
    tools=tools,
    tool_choice="auto",
)

response_message = response.choices[0].message
tool_calls = response_message.tool_calls

print("--- RAW RESPONSE INSPECTION (STEP 5) ---")
if tool_calls:
    tool_call = tool_calls[0]
    fn_name = tool_call.function.name
    fn_args = json.loads(tool_call.function.arguments)
    print(f"Model requested tool call: {fn_name}")
    print(f"Arguments extracted: {fn_args}\n")

    messages.append(response_message)
    if fn_name == "lookup_order_status":
        result = lookup_order_status(**fn_args)
        print(f"Local Python function executed. Result: {json.dumps(result)}\n")

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": fn_name,
            "content": json.dumps(result),
        })

        final_response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
        )
        print("--- FINAL MODEL ANSWER (STEP 7) ---")
        print(f"Assistant: {final_response.choices[0].message.content}")
