"""
assistant/conversation.py

The actual LLM call loop: this is the piece that was missing before --
everything up to now (calculations, db access, retrieval, tool schemas)
was ready to be called, but nothing was calling an LLM yet.

Written against the OpenAI-compatible chat-completions + tool-calling
API shape (the same one sample_open_ai_wrapper.py used), since that's
the most common shape for a "hosted LLM endpoint" and is what NeoStats
most likely provides. Point it at the real endpoint via env vars:

    LLM_BASE_URL   -- e.g. the NeoStats endpoint URL (OpenAI client accepts base_url=)
    LLM_API_KEY    -- the key NeoStats gives you at the event (NEVER hardcode this)
    LLM_MODEL      -- the model name NeoStats shares

If NeoStats' endpoint uses a different SDK/shape, only _call_llm() below
needs to change -- the loop logic, tool dispatch, and session handling
are provider-agnostic.

NOTE ON "AI coding tools will build whatever you ask for" (panel tip):
I'm handing you this loop, but you should be able to explain every piece
of it in the technical discussion -- read through _run_turn() below, it's
short and the comments explain each decision.
"""

from __future__ import annotations
import os
import json
from dataclasses import dataclass, field

from dotenv import load_dotenv

from db.access import Session
from assistant.tools import TOOL_SCHEMAS, execute_tool, build_system_prompt

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

MAX_TOOL_ITERATIONS = 6  # hard stop against an infinite tool-call loop (model
                          # keeps calling tools without ever producing a final
                          # answer) -- after this many rounds, force a plain
                          # answer instead of calling any more tools.


def _to_openai_tools(schemas: list[dict]) -> list[dict]:
    """Converts our provider-agnostic TOOL_SCHEMAS into the OpenAI
    chat-completions 'tools' format."""
    return [
        {
            "type": "function",
            "function": {
                "name": s["name"],
                "description": s["description"],
                "parameters": s["parameters"],
            },
        }
        for s in schemas
    ]


_AGENT_ONLY_TOOLS = {
    "lookup_customer",
    "search_customers",
    "lookup_bookings",
    "lookup_customer_payments",
    "lookup_damage_reports",
    "get_fleet_status_summary",
}
_CUSTOMER_ONLY_TOOLS = {
    "get_my_profile",
    "list_my_bookings",
    "get_my_payments",
    "get_my_damage_reports",
}


def _restricted_tool_schemas(session: Session) -> list[dict]:
    """
    Defense in depth, same spirit as db/access.py's internal re-checks:
    a customer session is never even OFFERED the agent-only tools, and an
    agent session is not offered customer-self tools that require a
    session.customer_id.
    The dispatcher (execute_tool) still enforces this independently --
    this is a second, cheaper layer, not a replacement for it.
    """
    excluded = _CUSTOMER_ONLY_TOOLS if session.role == "agent" else _AGENT_ONLY_TOOLS
    return [s for s in TOOL_SCHEMAS if s["name"] not in excluded]


class LLMError(Exception):
    """Wraps any failure talking to the LLM endpoint (timeout, rate limit,
    malformed response) so the caller can show a graceful message instead
    of crashing the session -- required by the hackathon FAQ: 'your
    application must remain usable throughout evaluation' even if the
    provided model is slow or rate-limited."""
    pass


_CLIENT_CACHE: dict[tuple[str, str | None], object] = {}


def _get_client():
    """
    Lazily builds and caches an OpenAI client keyed by (api_key, base_url)
    so HTTP/TLS connections are reused across turns (lower latency), while
    keeping module import credential-free for unit tests.
    """
    from openai import OpenAI
    api_key = (os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY") or "").strip()
    if not api_key:
        raise LLMError("OPENAI_API_KEY is not set. Put the NeoStats-provided key in your "
                        ".env file (see .env.example) -- never hardcode it in source.")
    base_url = (os.environ.get("LLM_BASE_URL") or "").strip() or None
    cache_key = (api_key, base_url)
    cached = _CLIENT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    kwargs = {"api_key": api_key, "timeout": 30.0, "max_retries": 2}
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)
    _CLIENT_CACHE[cache_key] = client
    return client


def _call_llm(client, model: str, messages: list[dict], tools: list[dict]):
    """The one place that actually talks to the LLM. Swap this function's
    body if NeoStats' endpoint isn't OpenAI-shaped; nothing else needs to
    change."""
    try:
        # gpt-6-luna rejects max_tokens; the output cap is max_completion_tokens.
        # It also defaults to a reasoning effort, and chat completions reject
        # function tools unless reasoning_effort is explicitly "none".
        # extra_body keeps "none" on the wire even if this SDK's type
        # list only documents low/medium/high.
        kwargs = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": 1000,
            "reasoning_effort": "none",
            "extra_body": {"reasoning_effort": "none"},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return client.chat.completions.create(**kwargs)
    except Exception as e:
        raise LLMError(f"LLM call failed: {e}") from e


def _extract_message(response):
    """Safely extracts the first choice message, raising LLMError on malformed responses."""
    try:
        choices = response.choices
        if not choices:
            raise LLMError("LLM returned an empty choices list.")
        return choices[0].message
    except LLMError:
        raise
    except Exception as e:
        raise LLMError(f"Malformed LLM response: {e}") from e


@dataclass
class Conversation:
    """
    Holds one chat session's message history + the Session (role/customer_id)
    it's scoped to. Create a new Conversation whenever the UI's 'start a new
    conversation' action fires (minimum requirement #3) -- don't reuse an old
    one across a role switch.
    """
    session: Session
    model: str = field(
        default_factory=lambda: (
            os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL") or "gpt-6-luna"
        ).strip()
    )
    messages: list[dict] = field(default_factory=list)
    last_sources: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.messages:
            self.messages = [{"role": "system", "content": build_system_prompt(self.session)}]

    def send(self, user_text: str) -> str:
        """
        Appends the user's message, runs the tool-calling loop until the
        model produces a final answer (no more tool calls), and returns
        that answer as plain text. Raises LLMError on provider failure --
        catch this in the UI layer and show a friendly "assistant is
        temporarily unavailable" message rather than crashing the chat.
        """
        self.messages.append({"role": "user", "content": user_text})
        self.last_sources = []
        client = _get_client()
        tools = _to_openai_tools(_restricted_tool_schemas(self.session))

        for _ in range(MAX_TOOL_ITERATIONS):
            response = _call_llm(client, self.model, self.messages, tools)
            msg = _extract_message(response)

            tool_calls = getattr(msg, "tool_calls", None)
            if not tool_calls:
                # Final answer -- no more tools requested.
                final_text = msg.content or ""
                self.messages.append({"role": "assistant", "content": final_text})
                return final_text

            # Record the assistant's tool-call request, then execute each
            # tool call through the SAME role-scoped dispatcher used
            # everywhere else -- the model never touches db/access.py or
            # policy/calculations.py directly.
            self.messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in tool_calls
                ],
            })

            for tc in tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                except (json.JSONDecodeError, ValueError) as e:
                    result = {"error": "invalid_arguments", "message": f"Invalid tool arguments JSON: {e}"}
                else:
                    result = execute_tool(self.session, tc.function.name, args)
                    src = result.get("source")
                    if src and src not in self.last_sources:
                        self.last_sources.append(src)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })

        # Hit MAX_TOOL_ITERATIONS without a final answer -- force one more
        # call with tools disabled so the model must respond in text,
        # rather than silently looping forever or returning nothing.
        forced = _call_llm(client, self.model, self.messages, tools=[])
        forced_msg = _extract_message(forced)
        final_text = forced_msg.content or (
            "I wasn't able to finish gathering the information needed to answer that -- "
            "could you ask again, maybe a bit more specifically?"
        )
        self.messages.append({"role": "assistant", "content": final_text})
        return final_text


def start_session(role: str, customer_id: str | None = None) -> Conversation:
    """
    Convenience entry point matching the hackathon's minimum requirement:
    'the evaluator can start a session as a specific customer_id or as a
    support agent.' Call this fresh whenever a new session/conversation
    starts (requirement #3) -- never mutate an existing Conversation's
    session to switch roles mid-chat.
    """
    session = Session(role=role, customer_id=customer_id)
    return Conversation(session=session)
