import base64
from email.message import EmailMessage
import os
from typing import Optional, Tuple

from flask import Flask, jsonify, request
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from openai import OpenAI

app = Flask(__name__)

# Only request the least-privileged scope needed to create Gmail drafts
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.compose"]

CLIENT_SECRETS_FILE = os.environ.get("GMAIL_CLIENT_SECRETS", "credentials.json")
TOKEN_FILE = os.environ.get("GMAIL_TOKEN_FILE", "token.json")

# 1. Get Nebius API key from Google Colab Secrets (fallback to environment variable)
try:
    from google.colab import userdata

    api_key = userdata.get("NEBIUS_API_KEY")
except Exception:
    api_key = os.environ.get("NEBIUS_API_KEY")

if not api_key:
    raise ValueError(
        "Missing NEBIUS_API_KEY. Set it in Colab Secrets or as an environment variable."
    )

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
- If appropriate, start the response with a line formatted as: Subject: <subject line>
"""

DEFAULT_STORE_CONTEXT = (
    "Standard production: 2-4 business days. Standard shipping: 3-5 business days. "
    "Personalized/made-to-order items start production quickly."
)


def get_gmail_service():
    """Authenticate via OAuth 2.0 and return an authorized Gmail API client."""
    creds: Optional[Credentials] = None

    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, GMAIL_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CLIENT_SECRETS_FILE):
                raise FileNotFoundError(
                    f"Missing '{CLIENT_SECRETS_FILE}'. Download OAuth client credentials "
                    "from Google Cloud Console and save them there."
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                CLIENT_SECRETS_FILE, GMAIL_SCOPES
            )
            # In local environments this opens a browser; in headless/Colab environments
            # you can use flow.run_console() or pre-generate token.json locally.
            creds = flow.run_local_server(port=0)

        with open(TOKEN_FILE, "w", encoding="utf-8") as token_out:
            token_out.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)


def draft_customer_email(
    customer_email: str,
    store_context: str = DEFAULT_STORE_CONTEXT,
    model: str = "Qwen/Qwen3-30B-A3B-Instruct-2507",
    temperature: float = 0.4,
) -> str:
    messages = [{"role": "system", "content": COMMUNICATION_SYSTEM_PROMPT}]

    if store_context.strip():
        messages.append(
            {
                "role": "system",
                "content": f"Store policy & order context:\n{store_context.strip()}",
            }
        )

    messages.append(
        {
            "role": "user",
            "content": f"Draft a reply to this customer email:\n\n{customer_email.strip()}",
        }
    )

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def split_subject_and_body(draft_text: str, fallback_subject: str) -> Tuple[str, str]:
    """Extract a leading 'Subject: ...' line if present, otherwise use fallback."""
    lines = draft_text.splitlines()
    if lines and lines[0].lower().startswith("subject:"):
        extracted_subject = lines[0].split(":", 1)[1].strip() or fallback_subject
        body = "\n".join(lines[1:]).lstrip("\r\n")
        return extracted_subject, body
    return fallback_subject, draft_text


def create_gmail_draft(
    to_address: Optional[str],
    subject: str,
    body_text: str,
    thread_id: Optional[str] = None,
) -> dict:
    """Create a draft message in the authenticated user's Gmail account."""
    service = get_gmail_service()

    mime_message = EmailMessage()
    mime_message.set_content(body_text)
    mime_message["Subject"] = subject
    if to_address:
        mime_message["To"] = to_address

    raw_bytes = mime_message.as_bytes()
    encoded_message = base64.urlsafe_b64encode(raw_bytes).decode("utf-8")

    draft_payload = {"message": {"raw": encoded_message}}
    if thread_id:
        draft_payload["message"]["threadId"] = thread_id

    created_draft = (
        service.users().drafts().create(userId="me", body=draft_payload).execute()
    )
    return created_draft


# 4. Endpoint to receive a message, draft a reply, and save it to Gmail Drafts
@app.route("/draft", methods=["POST"])
def handle_draft():
    data = request.get_json(silent=True) or {}
    customer_email = (data.get("message") or "").strip()

    if not customer_email:
        return (
            jsonify({"error": "Please provide a 'message' field in the JSON body."}),
            400,
        )

    store_context = data.get("store_context", DEFAULT_STORE_CONTEXT)
    to_address = (data.get("to") or "").strip() or None
    custom_subject = (data.get("subject") or "").strip()
    thread_id = (data.get("thread_id") or "").strip() or None

    try:
        generated_reply = draft_customer_email(
            customer_email=customer_email,
            store_context=store_context,
        )

        default_subj = custom_subject or "Re: Your HavenCrafted Order"
        subject, body = split_subject_and_body(generated_reply, default_subj)
        if custom_subject:
            subject = custom_subject

        gmail_draft = create_gmail_draft(
            to_address=to_address,
            subject=subject,
            body_text=body,
            thread_id=thread_id,
        )

        return jsonify(
            {
                "status": "draft_created",
                "draft_id": gmail_draft.get("id"),
                "message_id": (gmail_draft.get("message") or {}).get("id"),
                "subject": subject,
                "to": to_address,
            }
        ), 201
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    # Runs locally on http://127.0.0.1:5000
    app.run(host="0.0.0.0", port=5000)
