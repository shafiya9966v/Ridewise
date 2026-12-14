import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
import assistant.conversation as conv
from app import app
from tests.test_conversation_loop import FakeClient, _Msg, _Response


client = TestClient(app)


def test_ui_and_health_endpoints():
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok"}

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "RideWise Assist" in r_home.text


def test_session_creation_and_chat_flow(monkeypatch):
    fake = FakeClient([_Response(_Msg(content="Hello from RideWise!", tool_calls=None))])
    monkeypatch.setattr(conv, "_get_client", lambda: fake)

    # Valid customer session
    r_sess = client.post("/api/session", json={"role": "customer", "customer_id": "CUST0001"})
    assert r_sess.status_code == 200
    body = r_sess.json()
    assert body["customer"]["customer_id"] == "CUST0001"
    sid = body["session_id"]

    # Chat turn returns reply, sources, latency_ms
    r_chat = client.post("/api/chat", json={"session_id": sid, "message": "Hi"})
    assert r_chat.status_code == 200
    chat_body = r_chat.json()
    assert chat_body["reply"] == "Hello from RideWise!"
    assert isinstance(chat_body["latency_ms"], int)

    # Invalid customer_id returns 404
    r_bad = client.post("/api/session", json={"role": "customer", "customer_id": "CUST9999"})
    assert r_bad.status_code == 404

    # Agent session works without customer_id
    r_agent = client.post("/api/session", json={"role": "agent"})
    assert r_agent.status_code == 200
    assert r_agent.json()["role"] == "agent"


def test_chat_handles_llm_error_gracefully(monkeypatch):
    def _broken():
        raise conv.LLMError("rate limited")
    monkeypatch.setattr(conv, "_get_client", _broken)

    r_sess = client.post("/api/session", json={"role": "agent"})
    sid = r_sess.json()["session_id"]
    r_chat = client.post("/api/chat", json={"session_id": sid, "message": "hello"})
    assert r_chat.status_code == 503
    assert "rate limited" in r_chat.json()["detail"]
