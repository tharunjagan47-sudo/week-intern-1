# Week 1: LLM Tool Calling (Function Calling)

A Python implementation demonstrating how an LLM interacts with external Python functions using the Groq API (groq SDK) and openai/gpt-oss-120b.

## What is a Tool Call?
Large Language Models (LLMs) cannot directly query private databases or live APIs on their own. Tool calling connects an LLM to real code in four steps:
1. **Tool Definition (JSON Schema):** Pass a JSON schema describing lookup_order_status, its purpose, and its required order_id parameter.
2. **Tool Selection & Argument Extraction:** When asked about an order, the model outputs a structured tool_calls payload specifying the function name and arguments ({"order_id": "A123"}).
3. **Local Execution (Glue Code):** The Python script reads the tool request, executes lookup_order_status("A123") locally, and sends the returned dictionary back as a tool role message.
4. **Final Synthesis:** The model reads the tool result and responds in natural language.

## How to Run
1. Create and activate a virtual environment: `python -m venv venv` then `.\venv\Scripts\Activate.ps1`
2. Install dependencies: `python -m pip install groq python-dotenv`
3. Create a `.env` file in the root directory with `GROQ_API_KEY=your_api_key_here`
4. Run the script: `python main.py`
