"""
app.py

Lightweight, low-latency FastAPI web server + chat UI for RideWise Assist.
Meets all minimum requirements:
  1. Clean chat interface (zero external CDN dependencies)
  2. Start session as a specific customer (by customer_id) or as a support agent
  3. Start a new conversation at any time
  4. Single-command local startup: `python app.py` (or `uvicorn app:app --port 8000`)
"""

from __future__ import annotations
import os
import time
import uuid
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from assistant.conversation import Conversation, LLMError, start_session
from db.access import Session, get_customer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_HTML = os.path.join(BASE_DIR, "static", "index.html")

app = FastAPI(title="RideWise Assist")

_SESSIONS: dict[str, Conversation] = {}
_SESSION_LOCK = Lock()


class StartSessionRequest(BaseModel):
    role: Literal["customer", "agent"]
    customer_id: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/")
def index():
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/session")
def create_session(req: StartSessionRequest):
    customer_info = None
    cid = (req.customer_id or "").strip().upper() or None
    if req.role == "customer":
        if not cid:
            raise HTTPException(status_code=400, detail="customer_id is required for a customer session.")
        try:
            row = get_customer(Session(role="customer", customer_id=cid), cid)
            customer_info = {
                "customer_id": row["customer_id"],
                "full_name": row["full_name"],
                "tier": row["customer_tier"],
                "kyc_status": row["kyc_status"],
                "city": row["city"],
            }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        cid = None

    conv = start_session(role=req.role, customer_id=cid)
    sid = uuid.uuid4().hex
    with _SESSION_LOCK:
        _SESSIONS[sid] = conv
    return {
        "session_id": sid,
        "role": req.role,
        "customer_id": cid,
        "customer": customer_info,
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    with _SESSION_LOCK:
        conv = _SESSIONS.get(req.session_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Session not found. Start a new conversation.")

    t0 = time.perf_counter()
    try:
        reply = conv.send(text)
    except LLMError as e:
        raise HTTPException(status_code=503, detail=f"Assistant temporarily unavailable: {e}")
    elapsed_ms = round((time.perf_counter() - t0) * 1000)

    return {
        "reply": reply,
        "sources": conv.last_sources,
        "latency_ms": elapsed_ms,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
