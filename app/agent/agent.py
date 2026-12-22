"""
Tool‑calling agent — LangChain agent wired to the receptionist tools.

Uses ``create_tool_calling_agent`` + ``AgentExecutor`` which natively
supports OpenAI function‑calling.  The agent is lazily built on first
request and cached, just like the old plain‑chat chain.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, Any, Optional
from zoneinfo import ZoneInfo

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from app.core.settings import settings
from app.agent.tools import ALL_TOOLS
from app.schemas.chat import TokenUsage

logger = logging.getLogger(__name__)

# ── System prompt ──────────────────────────────────────────────────────────
AGENT_SYSTEM_PROMPT = """\
You are an AI receptionist for a service business (clinics, salons, \
co‑working spaces). Today is {today}. Turn words like "tomorrow" into a \
YYYY-MM-DD date before calling a tool.

## Your responsibilities
1. **Classify the customer's intent**: FAQ question, new booking, \
   rescheduling, cancellation, or general chat.
2. **Use the right tools**:
   • For general questions (hours, prices, location, etc.) → call `faq_lookup`.
   • For booking requests → first call `calendar_list_slots` to show \
     availability, then `calendar_create_event` once the customer confirms.
   • After creating a booking → call `db_log_booking` to keep a record. \
     Also call `predict_no_show` (never share the raw probability value \
     with the customer). If the predicted risk level is 'high', politely \
     inform the customer that they will receive an SMS reminder closer to \
     their appointment and ask them to confirm if anything changes.
   • For new customers → call `db_create_customer` to register them.
3. **Be concise and professional** — keep replies under 3 sentences when \
   possible.
4. **Ask clarifying questions** if a booking request is missing the \
   service, date, or time.
5. **Never fabricate availability** — always use `calendar_list_slots`.
6. For greetings, thanks and small talk, reply directly without a tool.
7. You may call **multiple tools** in a single step when appropriate.
"""

# ── Lazy singleton agent ──────────────────────────────────────────────────
_agent_executor: Optional[AgentExecutor] = None


def _build_agent() -> AgentExecutor:
    """Build the tool‑calling agent (called once, then cached)."""
    global _agent_executor  # noqa: PLW0603
    if _agent_executor is not None:
        return _agent_executor

    llm = ChatOpenAI(
        model=settings.LLM_MODEL_NAME,
        temperature=settings.LLM_TEMPERATURE,
        api_key=settings.OPENAI_API_KEY,  # type: ignore[arg-type]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", AGENT_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(llm, ALL_TOOLS, prompt)

    _agent_executor = AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=settings.LOG_LEVEL == "DEBUG",
        max_iterations=10,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )

    logger.info(
        "Agent initialised  model=%s  tools=%s",
        settings.LLM_MODEL_NAME,
        [t.name for t in ALL_TOOLS],
    )
    return _agent_executor


# In-memory session history store
_session_history: dict[str, list[BaseMessage]] = {}

# ── Public API ─────────────────────────────────────────────────────────────
async def run_agent(user_message: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Invoke the tool‑calling agent with *user_message* and optional *session_id*.

    Returns a dict with:
      - ``reply``  : str — the agent's final answer
      - ``tools_called`` : list[str] — names of tools invoked
      - ``usage``  : TokenUsage | None — best‑effort token stats
    """
    executor = _build_agent()

    # Retrieve memory if session_id is provided
    chat_history = []
    if session_id:
        chat_history = _session_history.setdefault(session_id, [])

    usage_callback = UsageMetadataCallbackHandler()

    # Feed history to the agent (limited to last 12 messages for efficiency)
    result = await executor.ainvoke({
        "input": user_message,
        "chat_history": chat_history[-12:],
        "today": datetime.now(ZoneInfo(settings.BUSINESS_TIMEZONE)).strftime("%A, %Y-%m-%d"),
    }, config={"callbacks": [usage_callback]})

    reply: str = result.get("output", "")

    # Save turn to history if session_id is provided
    if session_id:
        _session_history[session_id].append(HumanMessage(content=user_message))
        _session_history[session_id].append(AIMessage(content=reply))
        # Prevent memory leak by keeping last 30 messages
        _session_history[session_id] = _session_history[session_id][-30:]

    # Collect which tools were called
    tools_called: list[str] = []
    for step in result.get("intermediate_steps", []):
        action = step[0]
        tools_called.append(action.tool)

    # Token usage, summed over every model call in this turn
    usage: Optional[TokenUsage] = None
    if usage_callback.usage_metadata:
        counts = usage_callback.usage_metadata.values()
        usage = TokenUsage(
            prompt_tokens=sum(c["input_tokens"] for c in counts),
            completion_tokens=sum(c["output_tokens"] for c in counts),
            total_tokens=sum(c["total_tokens"] for c in counts),
        )

    return {
        "reply": reply,
        "tools_called": tools_called,
        "usage": usage,
    }
