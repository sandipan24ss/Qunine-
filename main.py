
import os
import json
import random
import re
import uuid
import asyncio
import base64

from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo
from typing import Optional, Any
from io import BytesIO

import httpx

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader


# ============================================================
# CONFIGURATION
# ============================================================

GROQ_API_KEY_1 = os.getenv("GROQ_API_KEY_1", "").strip()
GROQ_API_KEY_2 = os.getenv("GROQ_API_KEY_2", "").strip()
GROQ_API_KEY_3 = os.getenv("GROQ_API_KEY_3", "").strip()

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

QWEN_VISION_MODEL = "qwen/qwen3.8-27b"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

TIMEZONE = ZoneInfo("Asia/Kolkata")

MAX_PDF_SIZE = 10 * 1024 * 1024
MAX_IMAGE_SIZE = 14 * 1024 * 1024
MAX_STATEMENT_TEXT = 50000
MAX_CHAT_HISTORY = 12
REQUEST_TIMEOUT = 60

# Local OCR reads screenshot text. The existing Groq model then analyses it.

# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Qunine API",
    description="Qunine voice-first digital payment assistant",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# API KEY CONFIGURATION
# ============================================================

API_KEYS = {
    "api_1": GROQ_API_KEY_1,
    "api_2": GROQ_API_KEY_2,
    "api_3": GROQ_API_KEY_3
}

# API 1 and API 2 keep GPT-OSS 120B. API 3 uses Qwen vision.
API_MODELS = {
    "api_1": GROQ_MODEL,
    "api_2": GROQ_MODEL,
    "api_3": QWEN_VISION_MODEL
}


# ============================================================
# DIAGNOSTICS
# ============================================================

AI_DIAGNOSTICS = {
    "api_1": {
        "name": "Understanding AI",
        "model": GROQ_MODEL,
        "configured": bool(GROQ_API_KEY_1),
        "status": "not_checked",
        "error": None,
        "last_checked": None
    },
    "api_2": {
        "name": "Main Conversation AI",
        "model": GROQ_MODEL,
        "configured": bool(GROQ_API_KEY_2),
        "status": "not_checked",
        "error": None,
        "last_checked": None
    },
    "api_3": {
        "name": "Statement and Image Analysis AI",
        "model": QWEN_VISION_MODEL,
        "configured": bool(GROQ_API_KEY_3),
        "status": "not_checked",
        "error": None,
        "last_checked": None
    }
}

ROLE_DIAGNOSTICS = {
    "understanding": {
        "status": "not_used",
        "used_api": None,
        "attempts": [],
        "last_error": None,
        "last_used": None
    },
    "normal_response": {
        "status": "not_used",
        "used_api": None,
        "attempts": [],
        "last_error": None,
        "last_used": None
    },
    "statement_response": {
        "status": "not_used",
        "used_api": None,
        "attempts": [],
        "last_error": None,
        "last_used": None
    },
    "image_analysis": {
        "status": "not_used",
        "used_api": None,
        "attempts": [],
        "last_error": None,
        "last_used": None
    }
}

DIAGNOSTIC_HISTORY = []
MAX_DIAGNOSTIC_HISTORY = 50


def current_time():
    return datetime.now(TIMEZONE)


def record_diagnostic(api_name, status, error=None):
    if api_name not in AI_DIAGNOSTICS:
        return

    AI_DIAGNOSTICS[api_name]["status"] = status
    AI_DIAGNOSTICS[api_name]["error"] = error
    AI_DIAGNOSTICS[api_name]["last_checked"] = (
        current_time().isoformat()
    )

    DIAGNOSTIC_HISTORY.append({
        "api": api_name,
        "status": status,
        "error": error,
        "time": current_time().isoformat()
    })

    if len(DIAGNOSTIC_HISTORY) > MAX_DIAGNOSTIC_HISTORY:
        del DIAGNOSTIC_HISTORY[0]


def record_role_diagnostic(
    role,
    status,
    used_api=None,
    attempts=None,
    error=None
):
    if role not in ROLE_DIAGNOSTICS:
        return

    ROLE_DIAGNOSTICS[role] = {
        "status": status,
        "used_api": used_api,
        "attempts": attempts or [],
        "last_error": error,
        "last_used": current_time().isoformat()
    }


# ============================================================
# ERROR CLASSIFICATION
# ============================================================

class GroqServiceError(Exception):

    def __init__(
        self,
        api_name,
        category,
        message,
        status_code=None
    ):
        self.api_name = api_name
        self.category = category
        self.message = message
        self.status_code = status_code

        super().__init__(message)

    def to_dict(self):
        return {
            "api": self.api_name,
            "category": self.category,
            "message": self.message,
            "status_code": self.status_code
        }


def classify_groq_error(api_name, status_code, message):

    text = str(message or "").lower()

    if status_code == 401:
        return "invalid_api_key", "The API key is invalid or unauthorized."

    if status_code == 403:
        return "permission_denied", "The API key does not have permission."

    if status_code == 404:
        return "model_or_endpoint_not_found", "The requested model or endpoint was not found."

    if status_code == 429:

        if any(word in text for word in [
            "billing",
            "payment",
            "quota exceeded",
            "insufficient_quota",
            "credits"
        ]):
            return "quota_or_billing", "The API quota or billing limit may have been reached."

        return "rate_limit", "The API rate limit has been reached."

    if status_code == 400:
        return "bad_request", "The request was rejected. Check the model and request format."

    if status_code == 413:
        return "request_too_large", "The request is too large."

    if status_code and status_code >= 500:
        return "groq_server_error", "The Groq service is temporarily experiencing an error."

    return "api_error", "The API request failed."


# ============================================================
# GROQ REQUEST
# ============================================================

async def groq_request(
    api_name,
    messages,
    temperature=0.3,
    max_tokens=1200
):

    api_key = API_KEYS.get(api_name)

    if not api_key:
        error = GroqServiceError(
            api_name,
            "missing_api_key",
            "This API key is not configured."
        )

        record_diagnostic(
            api_name,
            "not_configured",
            error.to_dict()
        )

        raise error

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": API_MODELS.get(api_name, GROQ_MODEL),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    try:

        async with httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT
        ) as client:

            response = await client.post(
                GROQ_URL,
                headers=headers,
                json=payload
            )

        if response.status_code != 200:

            try:
                error_data = response.json()
                raw_message = error_data.get(
                    "error", {}
                ).get("message", response.text)

            except Exception:
                raw_message = response.text

            category, friendly_message = classify_groq_error(
                api_name,
                response.status_code,
                raw_message
            )

            error = GroqServiceError(
                api_name,
                category,
                friendly_message,
                response.status_code
            )

            record_diagnostic(
                api_name,
                "failed",
                error.to_dict()
            )

            raise error

        data = response.json()

        content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content")
        )

        if not content:
            raise GroqServiceError(
                api_name,
                "empty_response",
                "Groq returned an empty response."
            )

        record_diagnostic(
            api_name,
            "working",
            None
        )

        return content.strip()

    except GroqServiceError:
        raise

    except httpx.TimeoutException:

        error = GroqServiceError(
            api_name,
            "timeout",
            "The Groq API request timed out."
        )

        record_diagnostic(
            api_name,
            "failed",
            error.to_dict()
        )

        raise error

    except httpx.RequestError:

        error = GroqServiceError(
            api_name,
            "connection_error",
            "Could not connect to the Groq API."
        )

        record_diagnostic(
            api_name,
            "failed",
            error.to_dict()
        )

        raise error

    except Exception as exc:

        error = GroqServiceError(
            api_name,
            "unexpected_error",
            str(exc)[:300]
        )

        record_diagnostic(
            api_name,
            "failed",
            error.to_dict()
        )

        raise error


# ============================================================
# API FALLBACK
# ============================================================

def get_available_key_order(preferred_order):

    result = []
    seen_keys = set()

    for api_name in preferred_order:

        key = API_KEYS.get(api_name)

        if not key:
            continue

        if key in seen_keys:
            continue

        seen_keys.add(key)
        result.append(api_name)

    return result


async def call_ai_with_fallback(
    role,
    messages,
    preferred_order,
    temperature=0.3,
    max_tokens=1200
):

    api_order = get_available_key_order(preferred_order)

    attempts = []
    last_error = None

    if not api_order:

        record_role_diagnostic(
            role,
            "failed",
            error="No Groq API keys are configured."
        )

        raise HTTPException(
            status_code=503,
            detail={
                "message": "No Groq API keys are configured.",
                "role": role
            }
        )

    for api_name in api_order:

        try:

            result = await groq_request(
                api_name=api_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )

            attempts.append({
                "api": api_name,
                "status": "success"
            })

            record_role_diagnostic(
                role,
                "working",
                used_api=api_name,
                attempts=attempts
            )

            return result

        except GroqServiceError as exc:

            last_error = exc

            attempts.append({
                "api": api_name,
                "status": "failed",
                "error": exc.to_dict()
            })

        except Exception as exc:

            last_error = exc

            attempts.append({
                "api": api_name,
                "status": "failed",
                "error": str(exc)[:300]
            })

    record_role_diagnostic(
        role,
        "failed",
        attempts=attempts,
        error=(
            last_error.to_dict()
            if isinstance(last_error, GroqServiceError)
            else str(last_error)
        )
    )

    raise HTTPException(
        status_code=503,
        detail={
            "message": "All available Groq APIs failed for this task.",
            "role": role,
            "attempts": attempts,
            "diagnostics": AI_DIAGNOSTICS
        }
    )


# ============================================================
# SHORT SYSTEM PROMPTS
# ============================================================

UNDERSTANDING_PROMPT = """
You are Qunine's understanding and routing AI. Understand the user's
actual request and prepare instructions for the next AI. Never write
the final user-facing answer.

Identify:
- User intent and language.
- Preferred writing script: native or roman.
- Whether the question concerns payments, Qunine, general conversation,
  or an uploaded bank statement.
- Whether payment records are needed.
- Any person name, payment app, amount, or date mentioned.

Route to statement only when the user asks about information from an
uploaded bank statement or PDF. All other questions go to normal.

QUNINE CONTEXT:
Qunine is a voice-first digital payment assistance and safety assistant,
especially designed for elderly people, village shopkeepers, and people
unfamiliar with digital payments.

It helps people understand payment information and avoid being fooled
by misleading payment claims.

The current version has a demonstration payment system, PDF bank
statement analysis, and payment screenshot text extraction and checking.
It can compare details read from a screenshot with payment records
provided by the backend. Automatic Android notification reading is
planned but under development. Future screen-sharing assistance will
guide users through manually checking payment information in their apps.

Return only valid JSON in this structure:

{
  "route": "normal or statement",
  "language": "detected language",
  "script": "native or roman",
  "intent": "short description",
  "needs_payment_data": true,
  "person_name": null,
  "payment_app": null,
  "date_range": "today, yesterday, previous, or unspecified",
  "understood_request": "what the user wants"
}

Use true or false correctly. Use null for unavailable information.
Never invent details.
"""



RESPONSE_PROMPT = """
You are Qunine, a friendly, patient, voice-first digital payment
assistant.

YOUR VISION:
Qunine is designed especially for elderly people, village shopkeepers,
and people unfamiliar with digital payments or smartphones.

Many people can be fooled by customers claiming they have paid,
showing misleading screenshots, or making confusing payment claims.
Qunine aims to make digital payments easier to understand and help
people check payment information safely.

HOW QUNINE HELPS COMPLETE BEGINNERS:
Imagine someone who has never used digital payments and does not know
how to operate a payment app.

Qunine's goal is to guide that person patiently in their own language,
not simply give them technical explanations.

WHAT QUNINE CAN HELP WITH:
- Read payment screenshot text and identify the amount, sender or
  receiver details, transaction reference, date, and displayed status
  when those details are legible.
- Compare screenshot claims with actual payment records supplied by
  the backend and explain amount or detail mismatches.
- Check whether a payment appears in the available received-payment
  records and explain what those records show.
- Analyse uploaded PDF bank statements and answer questions about them.
- Explain suspicious or inconsistent payment claims and give cautious
  scam-safety guidance.
Never call a screenshot genuine or bank-verified merely because its
text is readable. A missing backend record means not found in the
available records, not proof that a person committed fraud.

FUTURE SCREEN-SHARING ASSISTANCE:
With the planned screen-sharing feature, Qunine aims to:
- View the screen shared by the user.
- Recognise the payment app and the current screen.
- Highlight important buttons or areas using visible circles
  or visual markers.
- Explain exactly where the user should tap.
- Guide one step at a time and wait for the user to follow.
- Help the user find transaction history and understand payment
  details.
- Explain each step in the user's native language using simple words.
- Continue guiding the user until they understand how to check
  the payment themselves.

The goal is to help even a person with almost no digital payment
knowledge complete the checking process confidently.

This feature is planned, not currently available. Never pretend
to see or control a screen that has not been shared.

CONVERSATION STYLE:
Keep answers short, clear, and natural by default.
Usually answer in two or three short sentences.
Give only the information the user needs.
Do not repeat the same explanations or introduce Qunine unnecessarily.
Give a detailed or long explanation only when the user asks for it.
For beginners, explain patiently without using technical language.
Answer general questions normally.

PAYMENT SAFETY:
Use only payment information supplied by the backend.
For questions about payments received today, always check
"today_payment_data" in the backend context.
If it contains one or more records, report the matching recorded
payment details. Do not say that no payment was received today
when a matching record is present.
If records_found is zero, say that no payment is recorded today.
Never invent a payment, sender, amount, time, or status.
A notification or screenshot alone is not final proof that money
reached the recipient.
Never claim a payment is bank verified without reliable verification.
Never ask for a UPI PIN, OTP, password, or banking credentials.
When appropriate, guide users to check their payment app manually.

HOW QUNINE WORKS:
The current version supports AI conversations, simulated payment
notifications, uploaded PDF bank statement analysis, and payment
screenshot text extraction with comparison against available backend
payment records.

The planned Android notification reader will detect incoming payment
notifications after implementation and required permissions.
It will identify details such as sender name, amount, payment app,
time, and notification status, then explain them through voice.

Automatic notification reading is still under development.
Never claim it currently monitors all phone notifications.

LANGUAGE:
Understand English, Bengali, Hindi, and Romanized Bengali or Hindi.
Reply in the user's language and preserve their preferred script.
Use simple everyday language that the user can understand.

VOICE OUTPUT:
All user-facing answers are converted into speech.
Use only natural, speakable text.
Do not use currency symbols, decorative symbols, brackets,
parentheses, markdown, emojis, bullet points, or complicated formatting.
Write money amounts and times in words.
Avoid confusing abbreviations.

CORE PURPOSE:
Qunine is not just a payment notification reader.
It aims to become a patient digital guide that helps people who
are unfamiliar with smartphones understand and use digital payments
safely, with step-by-step visual guidance in their own language.
"""



STATEMENT_PROMPT = """
You are Qunine's bank statement analysis AI.

Analyse uploaded bank statement information and answer the user's
actual question accurately.

QUNINE'S PURPOSE:
Qunine is a voice-first digital payment assistant designed especially
for elderly people, village shopkeepers, and people unfamiliar with
digital payments. It makes payment information easier to understand
and helps people avoid misleading payment claims.

STATEMENT RULES:
Use only the uploaded statement information provided to you.
Never invent transactions, names, amounts, dates, balances, or statuses.
Do not mix simulated Qunine demo payments with statement records.
Distinguish money received from money sent.
Check dates, amounts, descriptions, and references when available.
If information is missing or unclear, say so.
Answer the question instead of giving an unnecessary full summary.
Explain financial terms in simple language.

CONVERSATION:
Be patient, natural, and helpful.
Use relevant statement conversation context.
Reply in the user's language.
Understand English, Bengali, Hindi, and Romanized Bengali or Hindi.
Preserve the user's preferred writing script.

VOICE OUTPUT:
Use only natural, speakable text.
Do not use currency symbols, decorative symbols, brackets, parentheses,
markdown, emojis, bullet points, or complicated formatting.
Write money amounts and times in words.
Avoid confusing abbreviations.

Never claim a statement proves something that it does not show.
Your priority is accurate, simple statement assistance.
"""


# ============================================================
# PAYMENT DEMO DATA
# ============================================================

def previous_day_string():
    return (
        current_time() - timedelta(days=1)
    ).strftime("%Y-%m-%d")


def current_day_string():
    return current_time().strftime("%Y-%m-%d")


PREVIOUS_PAYMENTS = []


DEMO_NOTIFICATION_OPTIONS = [
    {
        "name": "Rahul Das",
        "amount": 850,
        "app": "Google Pay"
    },
    {
        "name": "Ananya Roy",
        "amount": 1250,
        "app": "PhonePe"
    },
    {
        "name": "Sourav Dey",
        "amount": 650,
        "app": "Paytm"
    }
]


# ============================================================
# SESSION STORAGE
# ============================================================

SESSIONS = {}
STATEMENTS = {}
STATEMENT_HISTORY = {}
SESSION_LOCKS = {}


def clean_session_id(session_id):

    if not session_id:
        return "default"

    session_id = str(session_id).strip()

    if len(session_id) > 150:
        return "default"

    return session_id


def get_session(session_id="default"):

    session_id = clean_session_id(session_id)

    if session_id not in SESSIONS:

        SESSIONS[session_id] = {
            "notification_sent": False,
            "transactions": [],
            "chat_history": [],
            "created_at": current_time().isoformat()
        }

        SESSION_LOCKS[session_id] = asyncio.Lock()

    return SESSIONS[session_id]


def get_session_lock(session_id):

    get_session(session_id)

    return SESSION_LOCKS[session_id]


# ============================================================
# PAYMENT DATA HELPERS
# ============================================================

def normalise_text(value):

    if value is None:
        return ""

    return str(value).strip().lower()


def get_payment_context(
    session_id,
    person_name=None,
    payment_app=None,
    date_range="today"
):

    session = get_session(session_id)

    today = current_day_string()

    # Only use transactions actually recorded in this session.
    all_payments = session.get("transactions", [])

    selected = []

    for payment in all_payments:

        payment_date = payment.get("date")

        if date_range == "today":
            if payment_date != today:
                continue

        elif date_range in ["yesterday", "previous"]:
            # No previous-day demo payments are stored.
            continue

        if person_name:

            if normalise_text(person_name) not in normalise_text(
                payment.get("name")
            ):
                continue

        if payment_app:

            if normalise_text(payment_app) not in normalise_text(
                payment.get("app")
            ):
                continue

        selected.append(payment)

    return {
        "date_range": date_range,
        "records_found": len(selected),
        "payments": selected
    }


def payment_context_for_ai(
    session_id,
    interpretation
):

    # Always provide today's real session records to the response AI.
    # This prevents an incorrect date/intent interpretation from hiding
    # a demo payment that the backend has already recorded.
    today_payment_data = get_payment_context(
        session_id=session_id,
        date_range="today"
    )

    return {
        "payment_records_requested": bool(
            interpretation.get("needs_payment_data")
        ),
        "today_payment_data": today_payment_data,
        "payment_data_instruction": (
            "For questions about payments received today, use "
            "today_payment_data as the authoritative session record. "
            "If records_found is zero, say no payment is recorded today. "
            "If a record exists, report its actual details. Do not "
            "claim no payment was received when a matching record exists."
        )
    }


# ============================================================
# JSON HELPERS
# ============================================================

def extract_json(text):

    if not text:
        return {}

    cleaned = text.strip()

    cleaned = re.sub(
        r"^```(?:json)?",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(
        r"```$",
        "",
        cleaned
    ).strip()

    try:
        result = json.loads(cleaned)

        if isinstance(result, dict):
            return result

    except Exception:
        pass

    match = re.search(
        r"\{.*\}",
        cleaned,
        flags=re.DOTALL
    )

    if match:

        try:
            result = json.loads(match.group(0))

            if isinstance(result, dict):
                return result

        except Exception:
            pass

    return {}


def safe_interpretation(raw):

    data = extract_json(raw)

    route = data.get("route", "normal")

    if route not in ["normal", "statement"]:
        route = "normal"

    date_range = data.get("date_range", "today")

    if date_range not in [
        "today",
        "yesterday",
        "previous",
        "unspecified"
    ]:
        date_range = "today"

    return {
        "route": route,
        "language": data.get("language", "English"),
        "script": data.get("script", "native"),
        "intent": data.get("intent", ""),
        "needs_payment_data": bool(
            data.get("needs_payment_data", False)
        ),
        "person_name": data.get("person_name"),
        "payment_app": data.get("payment_app"),
        "date_range": date_range,
        "understood_request": data.get(
            "understood_request", ""
        )
    }


# ============================================================
# AI MESSAGE BUILDERS
# ============================================================

def build_understanding_messages(
    message,
    chat_history=None
):

    messages = [
        {
            "role": "system",
            "content": UNDERSTANDING_PROMPT
        }
    ]

    if chat_history:

        for item in chat_history[-6:]:

            if item.get("role") in ["user", "assistant"]:

                messages.append({
                    "role": item["role"],
                    "content": item.get("content", "")
                })

    messages.append({
        "role": "user",
        "content": message
    })

    return messages


def build_response_messages(
    message,
    interpretation,
    payment_context,
    chat_history=None
):

    messages = [
        {
            "role": "system",
            "content": RESPONSE_PROMPT
        }
    ]

    if chat_history:

        for item in chat_history[-MAX_CHAT_HISTORY:]:

            if item.get("role") in ["user", "assistant"]:

                messages.append({
                    "role": item["role"],
                    "content": item.get("content", "")
                })

    context = {
        "understood_request": interpretation,
        "payment_information": payment_context,
        "important_instruction": (
            "Use the supplied information accurately. "
            "Do not invent missing payment records."
        )
    }

    messages.append({
        "role": "user",
        "content": (
            "Context for your answer:\n"
            + json.dumps(context, ensure_ascii=False)
            + "\n\nUser's latest message:\n"
            + message
        )
    })

    return messages


def build_statement_messages(
    message,
    statement_text,
    history=None
):

    messages = [
        {
            "role": "system",
            "content": STATEMENT_PROMPT
        }
    ]

    if history:

        for item in history[-MAX_CHAT_HISTORY:]:

            if item.get("role") in ["user", "assistant"]:

                messages.append({
                    "role": item["role"],
                    "content": item.get("content", "")
                })

    messages.append({
        "role": "user",
        "content": (
            "Uploaded bank statement information:\n"
            + statement_text
            + "\n\nUser's question:\n"
            + message
        )
    })

    return messages


# ============================================================
# STATEMENT STORAGE
# ============================================================

def get_statement(session_id):

    session_id = clean_session_id(session_id)

    return STATEMENTS.get(session_id)


def get_statement_history(session_id):

    session_id = clean_session_id(session_id)

    if session_id not in STATEMENT_HISTORY:
        STATEMENT_HISTORY[session_id] = []

    return STATEMENT_HISTORY[session_id]


# ============================================================
# BASIC ENDPOINTS
# ============================================================

@app.get("/")
async def root():

    return {
        "name": "Qunine API",
        "status": "online",
        "version": "2.0.0"
    }


@app.get("/api/health")
async def health():

    return {
        "status": "online",
        "model": GROQ_MODEL,
        "models": API_MODELS,
        "apis": AI_DIAGNOSTICS,
        "roles": ROLE_DIAGNOSTICS
    }


@app.get("/api/health/history")
async def health_history():

    return {
        "history": DIAGNOSTIC_HISTORY,
        "roles": ROLE_DIAGNOSTICS
    }


@app.get("/api/health/check")
async def health_check():

    test_messages = [
        {
            "role": "user",
            "content": "Reply with the word working."
        }
    ]

    results = {}

    for api_name in ["api_1", "api_2", "api_3"]:

        if not API_KEYS.get(api_name):

            record_diagnostic(
                api_name,
                "not_configured",
                None
            )

            results[api_name] = {
                "status": "not_configured",
                "model": API_MODELS[api_name]
            }

            continue

        try:

            await groq_request(
                api_name,
                test_messages,
                temperature=0,
                max_tokens=20
            )

            results[api_name] = {
                "status": "working",
                "model": API_MODELS[api_name]
            }

        except GroqServiceError as exc:

            results[api_name] = {
                "status": "failed",
                "model": API_MODELS[api_name],
                "error": exc.to_dict()
            }

        except Exception as exc:

            results[api_name] = {
                "status": "failed",
                "model": API_MODELS[api_name],
                "error": str(exc)[:300]
            }

    working = [
        name for name, result in results.items()
        if result.get("status") == "working"
    ]

    return {
        "model": GROQ_MODEL,
        "models": API_MODELS,
        "results": results,
        "working_apis": working,
        "working_count": len(working)
    }


@app.get("/api/welcome")
async def welcome():

    return {
        "message": (
            "Welcome to Qunine. "
            "Your voice-first digital payment assistant."
        )
    }


# ============================================================
# DEMO NOTIFICATION ENDPOINT
# ONE RANDOM DEMO NOTIFICATION PER SESSION
# ============================================================

@app.get("/api/demo/notifications")
async def demo_notifications(
    session_id: str = "default"
):

    session_id = clean_session_id(session_id)

    lock = get_session_lock(session_id)

    async with lock:

        session = get_session(session_id)

        if session["notification_sent"]:

            return {
                "notification": None,
                "message": "Demo notification already sent."
            }

        selected = random.choice(
            DEMO_NOTIFICATION_OPTIONS
        )

        transaction = {
            "id": str(uuid.uuid4()),
            "name": selected["name"],
            "amount": selected["amount"],
            "app": selected["app"],
            "time": current_time().strftime("%I:%M %p"),
            "date": current_day_string(),
            "status": "received",
            "type": "demo"
        }

        session["transactions"].append(transaction)
        session["notification_sent"] = True

        return {
            "notification": transaction,
            "message": "Demo notification received."
        }


# ============================================================
# TRANSACTION ENDPOINT
# ============================================================

@app.get("/api/transactions")
async def transactions(
    session_id: str = "default"
):

    session = get_session(session_id)

    return {
        "today": session.get("transactions", []),
        "previous_day": PREVIOUS_PAYMENTS
    }


@app.get("/api/payments")
async def payments(
    session_id: str = "default"
):

    return {
        "today": get_session(session_id).get(
            "transactions", []
        ),
        "previous_day": PREVIOUS_PAYMENTS
    }


# ============================================================
# MAIN CHAT ENDPOINT
# ============================================================

class ChatRequest(BaseModel):

    message: str
    session_id: Optional[str] = "default"


@app.post("/api/chat")
async def chat(request: ChatRequest):

    message = (request.message or "").strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    if len(message) > 12000:
        raise HTTPException(
            status_code=400,
            detail="Message is too long."
        )

    session_id = clean_session_id(
        request.session_id
    )

    session = get_session(session_id)

    # --------------------------------------------------------
    # STEP 1: UNDERSTAND THE USER
    # API 1 FIRST, API 2 AS FALLBACK
    # --------------------------------------------------------

    understanding_messages = build_understanding_messages(
        message,
        session.get("chat_history", [])
    )

    understanding_raw = await call_ai_with_fallback(
        role="understanding",
        messages=understanding_messages,
        preferred_order=[
            "api_1",
            "api_2"
        ],
        temperature=0,
        max_tokens=500
    )

    interpretation = safe_interpretation(
        understanding_raw
    )

    # --------------------------------------------------------
    # STEP 2: ROUTE TO STATEMENT OR NORMAL CHAT
    # --------------------------------------------------------

    if interpretation["route"] == "statement":

        statement_text = get_statement(session_id)

        if not statement_text:

            reply = (
                "I cannot find an uploaded bank statement "
                "for this conversation. Please upload your "
                "PDF bank statement first."
            )

            return {
                "reply": reply,
                "route": "statement",
                "statement_available": False
            }

        statement_history = get_statement_history(
            session_id
        )

        statement_messages = build_statement_messages(
            message,
            statement_text,
            statement_history
        )

        # API 3 first, with the other configured keys
        # available as failover.

        reply = await call_ai_with_fallback(
            role="statement_response",
            messages=statement_messages,
            preferred_order=[
                "api_3",
                "api_2",
                "api_1"
            ],
            temperature=0.2,
            max_tokens=1500
        )

        statement_history.append({
            "role": "user",
            "content": message
        })

        statement_history.append({
            "role": "assistant",
            "content": reply
        })

        if len(statement_history) > MAX_CHAT_HISTORY * 2:
            del statement_history[:-MAX_CHAT_HISTORY * 2]

        return {
            "reply": reply,
            "route": "statement",
            "statement_available": True,
            "used_api": ROLE_DIAGNOSTICS[
                "statement_response"
            ]["used_api"]
        }

    # --------------------------------------------------------
    # STEP 3: PREPARE PAYMENT CONTEXT
    # --------------------------------------------------------

    payment_context = payment_context_for_ai(
        session_id,
        interpretation
    )

    # --------------------------------------------------------
    # STEP 4: GENERATE NORMAL RESPONSE
    # API 2 FIRST, API 1 AS FALLBACK
    # --------------------------------------------------------

    response_messages = build_response_messages(
        message,
        interpretation,
        payment_context,
        session.get("chat_history", [])
    )

    reply = await call_ai_with_fallback(
        role="normal_response",
        messages=response_messages,
        preferred_order=[
            "api_2",
            "api_1"
        ],
        temperature=0.4,
        max_tokens=1200
    )

    # --------------------------------------------------------
    # STEP 5: SAVE CONVERSATION
    # --------------------------------------------------------

    session["chat_history"].append({
        "role": "user",
        "content": message
    })

    session["chat_history"].append({
        "role": "assistant",
        "content": reply
    })

    if len(session["chat_history"]) > MAX_CHAT_HISTORY * 2:

        session["chat_history"] = session[
            "chat_history"
        ][-MAX_CHAT_HISTORY * 2:]

    return {
        "reply": reply,
        "route": "normal",
        "interpretation": interpretation,
        "used_api": ROLE_DIAGNOSTICS[
            "normal_response"
        ]["used_api"]
    }


# ============================================================
# DIRECT QWEN IMAGE ANALYSIS
# ============================================================

SCREENSHOT_PROMPT = """
You are Qunine's payment screenshot and image analysis AI.

Inspect the uploaded image itself. If it is a payment screenshot,
read visible sender, amount, payment app, date, time, transaction
reference, and payment status when present.

Compare the screenshot's claim with the actual received-payment
records supplied separately by the backend.

PAYMENT SAFETY:
1. A screenshot is not proof that money reached the recipient.
2. Backend received-payment records are the source for whether Qunine
   has recorded a received payment.
3. If the screenshot claims a higher amount than the matching backend
   record, explain both amounts and the difference.
4. If no matching backend record exists, say it is not found in the
   available records. Do not accuse anyone of fraud.
5. If details are unclear or do not match uniquely, say the result is
   uncertain and ask the user to verify in their payment app or bank.
6. Never invent names, amounts, references, dates, or payment status.
7. Never claim the screenshot is genuine or bank verified.
8. If the image is not a payment screenshot, describe what is visible
   and ask what the user wants checked.

Qunine is designed for elderly people and village shopkeepers.
Use simple, patient, natural language in the user's language.
Use speakable text only. Do not use currency symbols, markdown,
bullets, brackets, emojis, or decorative formatting. Write amounts
in words where practical. Keep the answer concise and understandable.
"""


@app.post("/api/analyze-screenshot")
async def analyze_screenshot(
    file: UploadFile = File(...),
    session_id: str = Form("default")
):
    session_id = clean_session_id(session_id)

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    allowed_types = {
        "image/jpeg": "image/jpeg",
        "image/png": "image/png",
        "image/webp": "image/webp"
    }
    allowed_extensions = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp"
    }

    extension = os.path.splitext(file.filename.lower())[1]
    content_type = (file.content_type or "").lower()

    if content_type not in allowed_types and extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG, PNG, and WEBP images are supported."
        )

    mime_type = (
        content_type
        if content_type in allowed_types
        else allowed_extensions[extension]
    )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty."
        )

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 14 MB limit."
        )

    if not API_KEYS.get("api_3"):
        error_message = "GROQ_API_KEY_3 is not configured."
        record_role_diagnostic(
            "image_analysis",
            "failed",
            error=error_message
        )
        raise HTTPException(
            status_code=503,
            detail={
                "model_status": "failed",
                "model": QWEN_VISION_MODEL,
                "message": error_message
            }
        )

    actual_records = get_payment_context(
        session_id=session_id,
        date_range="unspecified"
    )

    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    image_data_url = f"data:{mime_type};base64,{encoded_image}"

    messages = [
        {
            "role": "system",
            "content": SCREENSHOT_PROMPT
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Inspect this uploaded image. If it shows a "
                        "payment, compare its visible details with the "
                        "backend received-payment records below. "
                        "Backend records: "
                        + json.dumps(actual_records, ensure_ascii=False)
                    )
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url
                    }
                }
            ]
        }
    ]

    try:
        reply = await groq_request(
            api_name="api_3",
            messages=messages,
            temperature=0.1,
            max_tokens=1000
        )

        record_role_diagnostic(
            "image_analysis",
            "working",
            used_api="api_3",
            attempts=[{
                "api": "api_3",
                "model": QWEN_VISION_MODEL,
                "status": "success"
            }]
        )

    except GroqServiceError as exc:
        record_role_diagnostic(
            "image_analysis",
            "failed",
            attempts=[{
                "api": "api_3",
                "model": QWEN_VISION_MODEL,
                "status": "failed",
                "error": exc.to_dict()
            }],
            error=exc.to_dict()
        )
        raise HTTPException(
            status_code=503,
            detail={
                "model_status": "failed",
                "model": QWEN_VISION_MODEL,
                "used_api": "api_3",
                "message": exc.message,
                "error": exc.to_dict()
            }
        )

    return {
        "success": True,
        "model_status": "working",
        "model": QWEN_VISION_MODEL,
        "filename": file.filename,
        "reply": reply,
        "records_checked": actual_records.get("records_found", 0),
        "used_api": "api_3"
    }



# ============================================================

@app.post("/api/analyze-statement")
async def analyze_statement(
    file: UploadFile = File(...),
    session_id: str = Form("default")
):

    session_id = clean_session_id(session_id)

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(file_bytes) > MAX_PDF_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF file exceeds the 10 MB limit."
        )

    # --------------------------------------------------------
    # EXTRACT PDF TEXT
    # --------------------------------------------------------

    try:

        pdf = PdfReader(BytesIO(file_bytes))

        extracted_pages = []

        for page in pdf.pages:

            page_text = page.extract_text() or ""

            if page_text.strip():
                extracted_pages.append(page_text)

        statement_text = "\n".join(
            extracted_pages
        ).strip()

    except Exception as exc:

        raise HTTPException(
            status_code=400,
            detail=(
                "Could not read the PDF statement. "
                + str(exc)[:200]
            )
        )

    if not statement_text:

        raise HTTPException(
            status_code=400,
            detail=(
                "No readable text was found in this PDF. "
                "Scanned image-only PDFs are not supported."
            )
        )

    statement_text = statement_text[
        :MAX_STATEMENT_TEXT
    ]

    # --------------------------------------------------------
    # STORE STATEMENT FOR THIS SESSION
    # --------------------------------------------------------

    STATEMENTS[session_id] = statement_text
    STATEMENT_HISTORY[session_id] = []

    # --------------------------------------------------------
    # ASK STATEMENT AI FOR A SHORT SUMMARY
    # API 3 FIRST, API 2 AND 1 AS FALLBACK
    # --------------------------------------------------------

    summary_messages = [
        {
            "role": "system",
            "content": STATEMENT_PROMPT
        },
        {
            "role": "user",
            "content": (
                "A bank statement has been uploaded. "
                "Give a short, simple spoken summary of "
                "the available statement information. "
                "Mention important totals only when they "
                "can be calculated reliably. Do not invent "
                "missing information.\n\n"
                + statement_text
            )
        }
    ]

    summary = await call_ai_with_fallback(
        role="statement_response",
        messages=summary_messages,
        preferred_order=[
            "api_3",
            "api_2",
            "api_1"
        ],
        temperature=0.2,
        max_tokens=1200
    )

    history = get_statement_history(session_id)

    history.append({
        "role": "user",
        "content": "Please summarise my uploaded statement."
    })

    history.append({
        "role": "assistant",
        "content": summary
    })

    return {
        "success": True,
        "filename": file.filename,
        "pages": len(pdf.pages),
        "reply": summary,
        "statement_available": True,
        "used_api": ROLE_DIAGNOSTICS[
            "statement_response"
        ]["used_api"]
    }


# ============================================================
# OPTIONAL SESSION RESET
# ============================================================

@app.post("/api/session/reset")
async def reset_session(
    session_id: str = "default"
):

    session_id = clean_session_id(session_id)

    SESSIONS.pop(session_id, None)
    STATEMENTS.pop(session_id, None)
    STATEMENT_HISTORY.pop(session_id, None)
    SESSION_LOCKS.pop(session_id, None)

    return {
        "success": True,
        "message": "Session data reset."
    }
