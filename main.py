import os
import json
import random
import re
import uuid
import asyncio
import base64
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Optional
from io import BytesIO
from urllib.parse import quote

import httpx
from fastapi import (
    FastAPI, HTTPException, UploadFile, File, Form,
    Header, Depends
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader


# ============================================================
# CONFIGURATION
# ============================================================

GROQ_API_KEY_1 = os.getenv("GROQ_API_KEY_1", "").strip()
GROQ_API_KEY_2 = os.getenv("GROQ_API_KEY_2", "").strip()
GROQ_API_KEY_3 = os.getenv("GROQ_API_KEY_3", "").strip()

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
QWEN_VISION_MODEL = "qwen/qwen3.8-27b"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# Firebase web-app configuration.
# The Firebase web API key is a public client identifier, not a service-account
# secret. Environment variables can still override the values when deployed.
FIREBASE_CONFIG = {
    "apiKey": "AIzaSyBcLX7dcMjK3CWrmWydS0KBMurNArcAK6g",
    "authDomain": "ai-atricle-hackathon-project.firebaseapp.com",
    "databaseURL": "https://ai-atricle-hackathon-project-default-rtdb.asia-southeast1.firebasedatabase.app",
    "projectId": "ai-atricle-hackathon-project",
    "storageBucket": "ai-atricle-hackathon-project.firebasestorage.app",
    "messagingSenderId": "428626180691",
    "appId": "1:428626180691:web:f5cc880da51882bb4464a6",
    "measurementId": "G-CEM4SLJDZ9"
}

FIREBASE_API_KEY = os.getenv(
    "FIREBASE_API_KEY", FIREBASE_CONFIG["apiKey"]
).strip()
FIREBASE_DATABASE_URL = os.getenv(
    "FIREBASE_DATABASE_URL", FIREBASE_CONFIG["databaseURL"]
).strip().rstrip("/")
FIREBASE_AUTH_LOOKUP_URL = (
    "https://identitytoolkit.googleapis.com/v1/accounts:lookup"
)

TIMEZONE = ZoneInfo("Asia/Kolkata")
MAX_PDF_SIZE = 10 * 1024 * 1024
MAX_IMAGE_SIZE = 14 * 1024 * 1024
MAX_STATEMENT_TEXT = 50000
MAX_CHAT_HISTORY = 12
REQUEST_TIMEOUT = 60
FIREBASE_TIMEOUT = 30


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Qunine API",
    description="Qunine voice-first digital payment assistant",
    version="3.0.0"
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
    role: {
        "status": "not_used",
        "used_api": None,
        "attempts": [],
        "last_error": None,
        "last_used": None
    }
    for role in [
        "understanding",
        "normal_response",
        "statement_response",
        "image_analysis"
    ]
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
    AI_DIAGNOSTICS[api_name]["last_checked"] = current_time().isoformat()

    DIAGNOSTIC_HISTORY.append({
        "api": api_name,
        "status": status,
        "error": error,
        "time": current_time().isoformat()
    })

    if len(DIAGNOSTIC_HISTORY) > MAX_DIAGNOSTIC_HISTORY:
        del DIAGNOSTIC_HISTORY[:-MAX_DIAGNOSTIC_HISTORY]


def record_role_diagnostic(
    role, status, used_api=None, attempts=None, error=None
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
    def __init__(self, api_name, category, message, status_code=None):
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
            "billing", "payment", "quota exceeded",
            "insufficient_quota", "credits"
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
    api_name, messages, temperature=0.3, max_tokens=1200
):
    api_key = API_KEYS.get(api_name)

    if not api_key:
        error = GroqServiceError(
            api_name, "missing_api_key", "This API key is not configured."
        )
        record_diagnostic(api_name, "not_configured", error.to_dict())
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
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            response = await client.post(
                GROQ_URL, headers=headers, json=payload
            )

        if response.status_code != 200:
            try:
                error_data = response.json()
                raw_message = error_data.get("error", {}).get(
                    "message", response.text
                )
            except Exception:
                raw_message = response.text

            category, friendly_message = classify_groq_error(
                api_name, response.status_code, raw_message
            )
            error = GroqServiceError(
                api_name, category, friendly_message, response.status_code
            )
            record_diagnostic(api_name, "failed", error.to_dict())
            raise error

        data = response.json()
        content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content")
        )

        if not content:
            raise GroqServiceError(
                api_name, "empty_response",
                "Groq returned an empty response."
            )

        record_diagnostic(api_name, "working")
        return content.strip()

    except GroqServiceError:
        raise
    except httpx.TimeoutException:
        error = GroqServiceError(
            api_name, "timeout", "The Groq API request timed out."
        )
        record_diagnostic(api_name, "failed", error.to_dict())
        raise error
    except httpx.RequestError:
        error = GroqServiceError(
            api_name, "connection_error", "Could not connect to the Groq API."
        )
        record_diagnostic(api_name, "failed", error.to_dict())
        raise error
    except Exception as exc:
        error = GroqServiceError(
            api_name, "unexpected_error", str(exc)[:300]
        )
        record_diagnostic(api_name, "failed", error.to_dict())
        raise error


# ============================================================
# API FALLBACK
# ============================================================

def get_available_key_order(preferred_order):
    result = []
    seen_keys = set()

    for api_name in preferred_order:
        key = API_KEYS.get(api_name)
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        result.append(api_name)

    return result


async def call_ai_with_fallback(
    role, messages, preferred_order,
    temperature=0.3, max_tokens=1200
):
    api_order = get_available_key_order(preferred_order)
    attempts = []
    last_error = None

    if not api_order:
        record_role_diagnostic(
            role, "failed",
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
                api_name, messages, temperature, max_tokens
            )
            attempts.append({"api": api_name, "status": "success"})
            record_role_diagnostic(
                role, "working", used_api=api_name, attempts=attempts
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

    final_error = (
        last_error.to_dict()
        if isinstance(last_error, GroqServiceError)
        else str(last_error)
    )
    record_role_diagnostic(
        role, "failed", attempts=attempts, error=final_error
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
# SYSTEM PROMPTS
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
by misleading payment claims/screenshots.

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
You are Qunine, a friendly, patient, voice-first digital payment assistant.

YOUR VISION:
Qunine is designed especially for elderly people, village shopkeepers,
and people unfamiliar with digital payments or smartphones.

Many people can be fooled by customers claiming they have paid,
showing misleading screenshots, or making confusing payment claims.
Qunine aims to make digital payments easier to understand and help
people check payment information safely.

HOW QUNINE HELPS COMPLETE BEGINNERS:
Imagine someone who has never used digital payments and does not know
how to operate a payment app. Guide that person patiently in their own
language, not simply give technical explanations.

WHAT QUNINE CAN HELP WITH:
- Read payment screenshot text and identify visible payment details.
- Compare screenshot claims with actual payment records supplied by
  the backend and explain mismatches.
- Check whether a payment appears in available received-payment records.
- Analyse uploaded PDF bank statements and answer questions.
- Explain suspicious or inconsistent claims cautiously.

A screenshot is not proof that money reached the recipient.
A missing backend record means not found in available records, not proof
that a person committed fraud.

FUTURE SCREEN-SHARING ASSISTANCE:
The planned screen-sharing feature aims to recognise the payment app,
highlight important areas, explain where to tap, and guide users one
step at a time. This feature is planned, not currently available.
Never pretend to see or control a screen that has not been shared.

CONVERSATION STYLE:
Keep answers short, clear, and natural by default, usually two or three
short sentences. Give detail only when asked. Explain patiently to
beginners and answer general questions normally.

PAYMENT SAFETY:
Use only payment information supplied by the backend.
For questions about payments received today, always check
"today_payment_data" in the backend context.
If it contains records, report matching recorded details.
If records_found is zero, say no payment is recorded today.
Never invent a payment, sender, amount, time, or status.
A notification or screenshot alone is not final proof that money
reached the recipient. Never claim bank verification without reliable
verification. Never ask for a UPI PIN, OTP, password, or banking login.

HOW QUNINE WORKS:
The current version supports AI conversations, simulated payment
notifications, uploaded PDF bank statement analysis, and payment
screenshot analysis against available backend payment records.
Automatic Android notification reading is still under development.
Never claim it currently monitors all phone notifications.

LANGUAGE:
Understand English, Bengali, Hindi, and Romanized Bengali or Hindi.
Reply in the user's language and preserve their preferred script.

VOICE OUTPUT:
Use only natural, speakable text. Do not use currency symbols,
decorative symbols, brackets, parentheses, markdown, emojis, bullets,
or complicated formatting. Write money amounts and times in words.

CORE PURPOSE:
Qunine aims to help people unfamiliar with smartphones understand
digital payments safely, with patient step-by-step guidance.
"""

STATEMENT_PROMPT = """
You are Qunine's bank statement analysis AI.

Analyse uploaded bank statement information and answer the user's
actual question accurately.

QUNINE'S PURPOSE:
Qunine is a voice-first digital payment assistant designed especially
for elderly people, village shopkeepers, and people unfamiliar with
digital payments.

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
Reply in the user's language and preserve their preferred script.
Understand English, Bengali, Hindi, and Romanized Bengali or Hindi.

VOICE OUTPUT:
Use only natural, speakable text. Do not use currency symbols,
decorative symbols, brackets, parentheses, markdown, emojis, bullets,
or complicated formatting. Write money amounts and times in words.

Never claim a statement proves something that it does not show.
"""

SCREENSHOT_PROMPT = """
You are Qunine's payment screenshot and image analysis AI.

Inspect the uploaded image itself. If it is a payment screenshot,
read visible sender, amount, payment app, date, time, transaction
reference, and payment status when present.

Compare the screenshot's claim with the actual received-payment
records supplied separately by the backend.

PAYMENT SAFETY:
1. A screenshot is not proof that money reached the recipient.
2. Backend received-payment records show what Qunine has recorded.
3. If the screenshot claims a higher amount than a matching backend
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


# ============================================================
# FIREBASE AUTHENTICATION
# ============================================================

async def authenticate_user(
    authorization: Optional[str] = Header(default=None)
):
    """
    Verify the Firebase ID token with Firebase Authentication.
    The UID is taken only from Firebase's verified response.
    """
    if not FIREBASE_API_KEY or not FIREBASE_DATABASE_URL:
        raise HTTPException(
            status_code=503,
            detail="Firebase is not configured on the backend."
        )

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Please sign in to your Qunine account."
        )

    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="A valid Firebase login token is required."
        )

    try:
        async with httpx.AsyncClient(timeout=FIREBASE_TIMEOUT) as client:
            response = await client.post(
                f"{FIREBASE_AUTH_LOOKUP_URL}?key={FIREBASE_API_KEY}",
                json={"idToken": token}
            )

        if response.status_code != 200:
            raise HTTPException(
                status_code=401,
                detail="Your login has expired. Please sign in again."
            )

        users = response.json().get("users", [])
        if not users or not users[0].get("localId"):
            raise HTTPException(
                status_code=401,
                detail="Firebase could not verify your account."
            )

        return {
            "uid": users[0]["localId"],
            "token": token,
            "email": users[0].get("email")
        }

    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=503,
            detail="Firebase authentication timed out."
        )
    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail="Could not connect to Firebase Authentication."
        )
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Firebase authentication is temporarily unavailable."
        )


# ============================================================
# PER-USER FIREBASE REALTIME DATABASE STORAGE
# ============================================================

# Backend data is stored separately from frontend chat_history:
# users/{verified_uid}/qunine_backend
#
# The user's Firebase ID token is used for RTDB REST access, so the
# database security rules evaluate the request as that signed-in user.

def firebase_user_data_url(auth):
    uid = quote(auth["uid"], safe="")
    token = quote(auth["token"], safe="")
    return (
        f"{FIREBASE_DATABASE_URL}/users/{uid}/qunine_backend.json"
        f"?auth={token}"
    )


def empty_user_data():
    return {
        "session": {
            "notification_sent": False,
            "transactions": [],
            "chat_history": [],
            "created_at": current_time().isoformat()
        },
        "statement": None,
        "statement_history": []
    }


def apply_user_data(uid, data):
    data = data or {}
    defaults = empty_user_data()
    session = data.get("session") or defaults["session"]

    # Repair malformed or older records safely.
    if not isinstance(session, dict):
        session = defaults["session"]

    session.setdefault("notification_sent", False)
    session.setdefault("transactions", [])
    session.setdefault("chat_history", [])
    session.setdefault("created_at", current_time().isoformat())

    if not isinstance(session["transactions"], list):
        session["transactions"] = []
    if not isinstance(session["chat_history"], list):
        session["chat_history"] = []

    SESSIONS[uid] = session
    STATEMENTS[uid] = data.get("statement")
    STATEMENT_HISTORY[uid] = (
        data.get("statement_history")
        if isinstance(data.get("statement_history"), list)
        else []
    )
    if uid not in SESSION_LOCKS:
        SESSION_LOCKS[uid] = asyncio.Lock()


async def load_firebase_user_data(auth):
    uid = auth["uid"]

    try:
        async with httpx.AsyncClient(timeout=FIREBASE_TIMEOUT) as client:
            response = await client.get(firebase_user_data_url(auth))

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail="Could not load your saved Qunine records."
            )

        apply_user_data(uid, response.json())
        return SESSIONS[uid]

    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=503,
            detail="Loading your saved records timed out."
        )
    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail="Could not connect to your Firebase database."
        )
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Could not read your saved Qunine records."
        )


async def save_firebase_user_data(auth):
    uid = auth["uid"]

    data = {
        "session": SESSIONS.get(uid) or empty_user_data()["session"],
        "statement": STATEMENTS.get(uid),
        "statement_history": STATEMENT_HISTORY.get(uid, [])
    }

    try:
        async with httpx.AsyncClient(timeout=FIREBASE_TIMEOUT) as client:
            response = await client.put(
                firebase_user_data_url(auth),
                json=data
            )

        if response.status_code not in (200, 204):
            # Do not expose the token or Firebase response body.
            raise HTTPException(
                status_code=502,
                detail="Firebase could not save your Qunine records."
            )

    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=503,
            detail="Saving your records timed out."
        )
    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail="Could not connect to Firebase to save your records."
        )
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Could not save your Qunine records."
        )


# ============================================================
# USER SESSION HELPERS
# ============================================================

SESSIONS = {}
STATEMENTS = {}
STATEMENT_HISTORY = {}
SESSION_LOCKS = {}


def clean_session_id(session_id):
    # The verified Firebase UID, never a client-provided session_id,
    # is used as the backend storage identity.
    if not session_id:
        return "default"
    session_id = str(session_id).strip()
    return session_id[:150] if session_id else "default"


def get_session(session_id="default"):
    session_id = clean_session_id(session_id)

    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "notification_sent": False,
            "transactions": [],
            "chat_history": [],
            "created_at": current_time().isoformat()
        }

    if session_id not in SESSION_LOCKS:
        SESSION_LOCKS[session_id] = asyncio.Lock()

    return SESSIONS[session_id]


def get_session_lock(session_id):
    get_session(session_id)
    return SESSION_LOCKS[session_id]


# ============================================================
# PAYMENT DATA HELPERS
# ============================================================

def previous_day_string():
    return (current_time() - timedelta(days=1)).strftime("%Y-%m-%d")


def current_day_string():
    return current_time().strftime("%Y-%m-%d")


PREVIOUS_PAYMENTS = []

DEMO_NOTIFICATION_OPTIONS = [
    {"name": "Rahul Das", "amount": 850, "app": "Google Pay"},
    {"name": "Ananya Roy", "amount": 1250, "app": "PhonePe"},
    {"name": "Sourav Dey", "amount": 650, "app": "Paytm"}
]


def normalise_text(value):
    return str(value).strip().lower() if value is not None else ""


def get_payment_context(
    session_id, person_name=None, payment_app=None, date_range="today"
):
    session = get_session(session_id)
    today = current_day_string()
    all_payments = session.get("transactions", [])
    selected = []

    for payment in all_payments:
        payment_date = payment.get("date")

        if date_range == "today" and payment_date != today:
            continue
        elif date_range in ["yesterday", "previous"]:
            continue

        if person_name and normalise_text(person_name) not in normalise_text(
            payment.get("name")
        ):
            continue

        if payment_app and normalise_text(payment_app) not in normalise_text(
            payment.get("app")
        ):
            continue

        selected.append(payment)

    return {
        "date_range": date_range,
        "records_found": len(selected),
        "payments": selected
    }


def payment_context_for_ai(session_id, interpretation):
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
            "If a record exists, report its actual details. Do not claim "
            "no payment was received when a matching record exists."
        )
    }


# ============================================================
# JSON AND AI MESSAGE HELPERS
# ============================================================

def extract_json(text):
    if not text:
        return {}

    cleaned = text.strip()
    cleaned = re.sub(
        r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE
    )
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
    except Exception:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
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
        "today", "yesterday", "previous", "unspecified"
    ]:
        date_range = "today"

    return {
        "route": route,
        "language": data.get("language", "English"),
        "script": data.get("script", "native"),
        "intent": data.get("intent", ""),
        "needs_payment_data": bool(data.get("needs_payment_data", False)),
        "person_name": data.get("person_name"),
        "payment_app": data.get("payment_app"),
        "date_range": date_range,
        "understood_request": data.get("understood_request", "")
    }


def build_understanding_messages(message, chat_history=None):
    messages = [{"role": "system", "content": UNDERSTANDING_PROMPT}]

    if chat_history:
        for item in chat_history[-6:]:
            if item.get("role") in ["user", "assistant"]:
                messages.append({
                    "role": item["role"],
                    "content": item.get("content", "")
                })

    messages.append({"role": "user", "content": message})
    return messages


def build_response_messages(
    message, interpretation, payment_context, chat_history=None
):
    messages = [{"role": "system", "content": RESPONSE_PROMPT}]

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


def build_statement_messages(message, statement_text, history=None):
    messages = [{"role": "system", "content": STATEMENT_PROMPT}]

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


def get_statement(session_id):
    return STATEMENTS.get(clean_session_id(session_id))


def get_statement_history(session_id):
    session_id = clean_session_id(session_id)
    if session_id not in STATEMENT_HISTORY:
        STATEMENT_HISTORY[session_id] = []
    return STATEMENT_HISTORY[session_id]


# ============================================================
# PUBLIC BASIC ENDPOINTS
# ============================================================

@app.get("/")
async def root():
    return {
        "name": "Qunine API",
        "status": "online",
        "version": "3.0.0"
    }


@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "model": GROQ_MODEL,
        "models": API_MODELS,
        "apis": AI_DIAGNOSTICS,
        "roles": ROLE_DIAGNOSTICS,
        "firebase_configured": bool(
            FIREBASE_API_KEY and FIREBASE_DATABASE_URL
        )
    }


@app.get("/api/health/history")
async def health_history():
    return {
        "history": DIAGNOSTIC_HISTORY,
        "roles": ROLE_DIAGNOSTICS
    }


@app.get("/api/health/check")
async def health_check():
    test_messages = [{
        "role": "user",
        "content": "Reply with the word working."
    }]
    results = {}

    for api_name in ["api_1", "api_2", "api_3"]:
        if not API_KEYS.get(api_name):
            record_diagnostic(api_name, "not_configured")
            results[api_name] = {
                "status": "not_configured",
                "model": API_MODELS[api_name]
            }
            continue

        try:
            await groq_request(
                api_name, test_messages, temperature=0, max_tokens=20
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
# AUTHENTICATED DEMO NOTIFICATION
# One demo notification per Firebase user account.
# ============================================================

@app.get("/api/demo/notifications")
async def demo_notifications(
    auth=Depends(authenticate_user)
):
    uid = auth["uid"]
    await load_firebase_user_data(auth)

    lock = get_session_lock(uid)
    async with lock:
        session = get_session(uid)

        if session.get("notification_sent"):
            return {
                "notification": None,
                "message": "Demo notification already sent."
            }

        selected = random.choice(DEMO_NOTIFICATION_OPTIONS)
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
        await save_firebase_user_data(auth)

        return {
            "notification": transaction,
            "message": "Demo notification received."
        }


# ============================================================
# AUTHENTICATED TRANSACTION ENDPOINTS
# ============================================================

@app.get("/api/transactions")
async def transactions(
    session_id: Optional[str] = None,
    auth=Depends(authenticate_user)
):
    uid = auth["uid"]
    await load_firebase_user_data(auth)
    session = get_session(uid)

    return {
        "today": session.get("transactions", []),
        "previous_day": PREVIOUS_PAYMENTS
    }


@app.get("/api/payments")
async def payments(
    session_id: Optional[str] = None,
    auth=Depends(authenticate_user)
):
    uid = auth["uid"]
    await load_firebase_user_data(auth)

    return {
        "today": get_session(uid).get("transactions", []),
        "previous_day": PREVIOUS_PAYMENTS
    }


# ============================================================
# MAIN CHAT ENDPOINT
# ============================================================

class ChatRequest(BaseModel):
    message: str
    # Kept for compatibility with the existing frontend.
    # It is NOT used as the account identity.
    session_id: Optional[str] = "default"


@app.post("/api/chat")
async def chat(
    request: ChatRequest,
    auth=Depends(authenticate_user)
):
    message = (request.message or "").strip()

    if not message:
        raise HTTPException(
            status_code=400, detail="Message cannot be empty."
        )
    if len(message) > 12000:
        raise HTTPException(
            status_code=400, detail="Message is too long."
        )

    uid = auth["uid"]
    await load_firebase_user_data(auth)
    session = get_session(uid)

    understanding_messages = build_understanding_messages(
        message, session.get("chat_history", [])
    )
    understanding_raw = await call_ai_with_fallback(
        role="understanding",
        messages=understanding_messages,
        preferred_order=["api_1", "api_2"],
        temperature=0,
        max_tokens=500
    )
    interpretation = safe_interpretation(understanding_raw)

    if interpretation["route"] == "statement":
        statement_text = get_statement(uid)

        if not statement_text:
            return {
                "reply": (
                    "I cannot find an uploaded bank statement "
                    "for this conversation. Please upload your "
                    "PDF bank statement first."
                ),
                "route": "statement",
                "statement_available": False
            }

        statement_history = get_statement_history(uid)
        statement_messages = build_statement_messages(
            message, statement_text, statement_history
        )
        reply = await call_ai_with_fallback(
            role="statement_response",
            messages=statement_messages,
            preferred_order=["api_3", "api_2", "api_1"],
            temperature=0.2,
            max_tokens=1500
        )

        statement_history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply}
        ])
        if len(statement_history) > MAX_CHAT_HISTORY * 2:
            del statement_history[:-MAX_CHAT_HISTORY * 2]

        await save_firebase_user_data(auth)
        return {
            "reply": reply,
            "route": "statement",
            "statement_available": True,
            "used_api": ROLE_DIAGNOSTICS["statement_response"]["used_api"]
        }

    payment_context = payment_context_for_ai(uid, interpretation)
    response_messages = build_response_messages(
        message,
        interpretation,
        payment_context,
        session.get("chat_history", [])
    )
    reply = await call_ai_with_fallback(
        role="normal_response",
        messages=response_messages,
        preferred_order=["api_2", "api_1"],
        temperature=0.4,
        max_tokens=1200
    )

    session["chat_history"].extend([
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply}
    ])
    if len(session["chat_history"]) > MAX_CHAT_HISTORY * 2:
        session["chat_history"] = session["chat_history"][
            -MAX_CHAT_HISTORY * 2:
        ]

    await save_firebase_user_data(auth)
    return {
        "reply": reply,
        "route": "normal",
        "interpretation": interpretation,
        "used_api": ROLE_DIAGNOSTICS["normal_response"]["used_api"]
    }


# ============================================================
# PAYMENT SCREENSHOT ANALYSIS
# ============================================================

@app.post("/api/analyze-screenshot")
async def analyze_screenshot(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    auth=Depends(authenticate_user)
):
    uid = auth["uid"]
    await load_firebase_user_data(auth)

    if not file.filename:
        raise HTTPException(
            status_code=400, detail="No filename provided."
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

    if (
        content_type not in allowed_types
        and extension not in allowed_extensions
    ):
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
            status_code=400, detail="The uploaded image is empty."
        )
    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413, detail="Image exceeds the 14 MB limit."
        )

    if not API_KEYS.get("api_3"):
        error_message = "GROQ_API_KEY_3 is not configured."
        record_role_diagnostic(
            "image_analysis", "failed", error=error_message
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
        session_id=uid, date_range="unspecified"
    )
    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    image_data_url = f"data:{mime_type};base64,{encoded_image}"

    messages = [
        {"role": "system", "content": SCREENSHOT_PROMPT},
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
                    "image_url": {"url": image_data_url}
                }
            ]
        }
    ]

    try:
        reply = await groq_request(
            "api_3", messages, temperature=0.1, max_tokens=1000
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
# PDF BANK STATEMENT ANALYSIS
# ============================================================

@app.post("/api/analyze-statement")
async def analyze_statement(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    auth=Depends(authenticate_user)
):
    uid = auth["uid"]
    await load_firebase_user_data(auth)

    if not file.filename:
        raise HTTPException(
            status_code=400, detail="No filename provided."
        )
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Only PDF files are supported."
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=400, detail="The uploaded file is empty."
        )
    if len(file_bytes) > MAX_PDF_SIZE:
        raise HTTPException(
            status_code=413, detail="PDF file exceeds the 10 MB limit."
        )

    try:
        pdf = PdfReader(BytesIO(file_bytes))
        extracted_pages = [
            page.extract_text() or ""
            for page in pdf.pages
        ]
        statement_text = "\n".join(
            page for page in extracted_pages if page.strip()
        ).strip()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read the PDF statement."
        )

    if not statement_text:
        raise HTTPException(
            status_code=400,
            detail=(
                "No readable text was found in this PDF. "
                "Scanned image-only PDFs are not supported."
            )
        )

    statement_text = statement_text[:MAX_STATEMENT_TEXT]
    STATEMENTS[uid] = statement_text
    STATEMENT_HISTORY[uid] = []

    summary_messages = [
        {"role": "system", "content": STATEMENT_PROMPT},
        {
            "role": "user",
            "content": (
                "A bank statement has been uploaded. Give a short, "
                "simple spoken summary of the available statement "
                "information. Mention important totals only when they "
                "can be calculated reliably. Do not invent missing "
                "information.\n\n" + statement_text
            )
        }
    ]

    summary = await call_ai_with_fallback(
        role="statement_response",
        messages=summary_messages,
        preferred_order=["api_3", "api_2", "api_1"],
        temperature=0.2,
        max_tokens=1200
    )

    history = get_statement_history(uid)
    history.extend([
        {
            "role": "user",
            "content": "Please summarise my uploaded statement."
        },
        {"role": "assistant", "content": summary}
    ])

    # Persist the statement and its conversation history to this user's
    # Firebase account. It is not written to the user's Gmail inbox.
    await save_firebase_user_data(auth)

    return {
        "success": True,
        "filename": file.filename,
        "pages": len(pdf.pages),
        "reply": summary,
        "statement_available": True,
        "used_api": ROLE_DIAGNOSTICS["statement_response"]["used_api"]
    }


# ============================================================
# RESET ONLY THE AUTHENTICATED USER'S QUNINE DATA
# ============================================================

@app.post("/api/session/reset")
async def reset_session(
    session_id: Optional[str] = None,
    auth=Depends(authenticate_user)
):
    uid = auth["uid"]
    await load_firebase_user_data(auth)

    SESSIONS[uid] = {
        "notification_sent": False,
        "transactions": [],
        "chat_history": [],
        "created_at": current_time().isoformat()
    }
    STATEMENTS[uid] = None
    STATEMENT_HISTORY[uid] = []

    await save_firebase_user_data(auth)

    return {
        "success": True,
        "message": "Your Qunine session data has been reset."
    }
