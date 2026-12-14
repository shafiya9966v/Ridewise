"""
Tests assistant/conversation.py's tool-calling LOOP mechanics -- append
tool-call request -> dispatch via execute_tool() -> feed result back ->
get final answer -- using a scripted fake client instead of a real LLM.

This does NOT test whether a real LLM behaves well; it tests that our
orchestration code wires tool calls to the right dispatcher and produces
a sane final message, which is the part we actually control and which a
real-endpoint-dependent test couldn't verify offline anyway.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import assistant.conversation as conv
from assistant.tools import execute_tool
from db.access import Session, get_payments_for_booking, summarize_booking_payments


class _FnCall:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, id_, name, arguments):
        self.id = id_
        self.function = _FnCall(name, arguments)


class _Msg:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Choice:
    def __init__(self, message):
        self.message = message


class _Response:
    def __init__(self, message):
        self.choices = [_Choice(message)]


class FakeClient:
    """Returns pre-scripted responses in order, one per .create() call,
    so a test can script a multi-turn tool-calling exchange deterministically."""
    def __init__(self, scripted_responses):
        self._responses = list(scripted_responses)
        self.calls = []

    class _Chat:
        def __init__(self, outer):
            self._outer = outer
        class _Completions:
            def __init__(self, outer):
                self._outer = outer
            def create(self, **kwargs):
                self._outer.calls.append(kwargs)
                return self._outer._responses.pop(0)
        @property
        def completions(self):
            return FakeClient._Chat._Completions(self._outer)

    @property
    def chat(self):
        return FakeClient._Chat(self)


def test_single_tool_call_then_final_answer(monkeypatch):
    """Scenario: user asks about a late fee; model calls calculate_late_fee
    once, then produces a final text answer using the tool's result."""
    tool_call = _ToolCall(
        id_="call_1",
        name="calculate_late_fee",
        arguments=json.dumps({
            "scheduled_end": "2026-01-01 10:00:00",
            "actual_return": "2026-01-01 11:05:00",
            "hourly_rate": 100,
            "customer_tier": "STANDARD",
        }),
    )
    first_response = _Response(_Msg(content=None, tool_calls=[tool_call]))
    second_response = _Response(_Msg(
        content="Your vehicle was returned 1h5m late, so 2 late hours were charged "
                "at 1.5x the hourly rate -- a late fee of ₹300 (plus GST), per the "
                "Late Return & Damage Penalty Schedule.",
        tool_calls=None,
    ))
    fake = FakeClient([first_response, second_response])
    monkeypatch.setattr(conv, "_get_client", lambda: fake)

    session = Session(role="agent")
    c = conv.Conversation(session=session, model="fake-model")
    reply = c.send("How much is the late fee on this booking?")

    assert "300" in reply
    assert len(fake.calls) == 2, "expected exactly 2 LLM calls: one producing the tool call, one producing the final answer"

    # Check the tool result that got fed back as a 'tool' message is the
    # REAL calculated value, not something the fake client made up --
    # this is the actual thing worth testing: did execute_tool() get
    # invoked correctly from inside the loop.
    tool_messages = [m for m in c.messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    tool_result = json.loads(tool_messages[0]["content"])
    assert tool_result["result"]["fee_excl_gst"] == 300.0
    assert tool_result["result"]["hours_charged"] == 2
    assert "RW-POL-04" in tool_result["source"]


def test_customer_session_never_offered_agent_only_tools(monkeypatch):
    """The model should not even be given lookup_customer / lookup_bookings /
    get_fleet_status_summary as options when the session is a customer --
    not just blocked if it tries."""
    fake = FakeClient([_Response(_Msg(content="ok", tool_calls=None))])
    monkeypatch.setattr(conv, "_get_client", lambda: fake)

    session = Session(role="customer", customer_id="CUST0001")
    c = conv.Conversation(session=session, model="fake-model")
    c.send("hello")

    sent_tools = fake.calls[0]["tools"]
    sent_tool_names = {t["function"]["name"] for t in sent_tools}
    assert "lookup_customer" not in sent_tool_names
    assert "search_customers" not in sent_tool_names
    assert "lookup_bookings" not in sent_tool_names
    assert "lookup_customer_payments" not in sent_tool_names
    assert "lookup_damage_reports" not in sent_tool_names
    assert "get_fleet_status_summary" not in sent_tool_names
    assert "list_my_bookings" in sent_tool_names  # customer-safe tool still offered


def test_agent_session_never_offered_customer_self_tools(monkeypatch):
    fake = FakeClient([_Response(_Msg(content="ok", tool_calls=None))])
    monkeypatch.setattr(conv, "_get_client", lambda: fake)

    session = Session(role="agent")
    c = conv.Conversation(session=session, model="fake-model")
    c.send("hello")

    sent_tool_names = {t["function"]["name"] for t in fake.calls[0]["tools"]}
    assert "get_my_profile" not in sent_tool_names
    assert "list_my_bookings" not in sent_tool_names
    assert "get_my_payments" not in sent_tool_names
    assert "get_my_damage_reports" not in sent_tool_names
    assert "lookup_customer" in sent_tool_names


def test_payment_remarks_wrapped_and_summary_deterministic():
    agent = Session(role="agent")
    payments = get_payments_for_booking(agent, "B-0004")
    assert all(isinstance(p["remarks"], dict) and "untrusted_text" in p["remarks"] for p in payments if p["remarks"] is not None)
    summary = summarize_booking_payments(agent, "B-0004")
    assert summary["booking_installments_paid"] == 2
    assert summary["rental_amount_paid"] == 480.0
    assert summary["rental_gst_paid"] == 86.4


def test_tool_error_resilience_and_invalid_json(monkeypatch):
    bad_json_call = _ToolCall("call_bad", "get_booking_details", "{not-json")
    none_late_call = _ToolCall("call_none", "calculate_late_fee", json.dumps({
        "scheduled_end": "2026-01-01 10:00:00",
        "actual_return": None,
        "hourly_rate": 100,
        "customer_tier": "STANDARD",
    }))
    fake = FakeClient([
        _Response(_Msg(content=None, tool_calls=[bad_json_call, none_late_call])),
        _Response(_Msg(content="Handled errors safely.", tool_calls=None)),
    ])
    monkeypatch.setattr(conv, "_get_client", lambda: fake)

    c = conv.Conversation(session=Session(role="agent"), model="fake-model")
    reply = c.send("test bad calls")
    assert reply == "Handled errors safely."
    tool_msgs = [json.loads(m["content"]) for m in c.messages if m.get("role") == "tool"]
    assert tool_msgs[0]["error"] == "invalid_arguments"
    assert tool_msgs[1]["error"] == "not_found_or_invalid"
    # Unexpected kwargs to list_vehicles should not raise TypeError
    res = execute_tool(Session(role="agent"), "list_vehicles", {"hub_name": "koramangala", "extra": 123})
    assert "result" in res and len(res["result"]) > 0


def test_max_iterations_forces_a_final_answer(monkeypatch):
    """If the model keeps calling tools forever, the loop must still
    terminate with SOME answer, not hang or crash."""
    looping_tool_call = _ToolCall("call_x", "get_my_profile", "{}")
    always_wants_a_tool = _Response(_Msg(content=None, tool_calls=[looping_tool_call]))
    forced_final = _Response(_Msg(content="Here's what I could find so far.", tool_calls=None))

    responses = [always_wants_a_tool] * conv.MAX_TOOL_ITERATIONS + [forced_final]
    fake = FakeClient(responses)
    monkeypatch.setattr(conv, "_get_client", lambda: fake)

    session = Session(role="agent")
    c = conv.Conversation(session=session, model="fake-model")
    reply = c.send("loop forever please")

    assert reply == "Here's what I could find so far."
    # MAX_TOOL_ITERATIONS normal calls + 1 forced tools=[] call
    assert len(fake.calls) == conv.MAX_TOOL_ITERATIONS + 1
    assert fake.calls[-1]["tools"] == []


if __name__ == "__main__":
    print("Run with: python -m pytest tests/test_conversation_loop.py -v  (needs pytest's monkeypatch fixture)")
