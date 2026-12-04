import os
from flask import Flask, request, jsonify
from openai import OpenAI

app = Flask(__name__)

# 1. Get API key from Google Colab Secrets (fallback to environment variable)
try:
    from google.colab import userdata
    api_key = userdata.get("NEBIUS_API_KEY")
except Exception:
    api_key = os.environ.get("NEBIUS_API_KEY")

if not api_key:
    raise ValueError("Missing NEBIUS_API_KEY. Set it in Colab Secrets or as an environment variable.")

# 2. Initialize Nebius Token Factory client
client = OpenAI(
    base_url="https://api.tokenfactory.nebius.com/v1/",
    api_key=api_key,
)

# 3. System prompt & default store context
COMMUNICATION_SYSTEM_PROMPT = """
You are the Communications & Customer Support Agent for a print-on-demand (POD) Etsy business.
Draft polite, clear, warm, and concise email replies for human review before sending.

Guidelines:
- Never invent tracking numbers, guaranteed delivery dates, or unauthorized refunds.
- Note POD realities naturally when relevant (production + shipping timelines, slight colour or print-placement variations).
- Ask for missing details like order number or clear photos if an item arrived damaged/misprinted.
- Keep bracketed placeholders like [Order Number], [Tracking Link], or [Store Name] where the owner needs to verify details.
"""

DEFAULT_STORE_CONTEXT = (
    "Standard production: 2-4 business days. Standard shipping: 3-5 business days. "
    "Personalized/made-to-order items start production quickly."
)


def draft_customer_email(
    customer_email: str,
    store_context: str = DEFAULT_STORE_CONTEXT,
    model: str = "Qwen/Qwen3-30B-A3B-Instruct-2507",
    temperature: float = 0.4,
) -> str:
    messages = [{"role": "system", "content": COMMUNICATION_SYSTEM_PROMPT}]

    if store_context.strip():
        messages.append({
            "role": "system",
            "content": f"Store policy & order context:\n{store_context.strip()}",
        })

    messages.append({
        "role": "user",
        "content": f"Draft a reply to this customer email:\n\n{customer_email.strip()}",
    })

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content


# 4. Web server endpoint to receive messages and return a drafted reply
@app.route("/draft", methods=["POST"])
def handle_draft():
    data = request.get_json(silent=True) or {}
    customer_email = data.get("message", "").strip()

    if not customer_email:
        return jsonify({"error": "Please provide a 'message' field in the JSON body."}), 400

    store_context = data.get("store_context", DEFAULT_STORE_CONTEXT)

    try:
        reply = draft_customer_email(
            customer_email=customer_email,
            store_context=store_context,
        )
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Runs locally on http://127.0.0.1:5000
    app.run(host="0.0.0.0", port=5000)
