"""The agent loop: an LLM that decides which tools to call, and when.

  1. Send the conversation + the tool menu (TOOL_SCHEMAS) to the LLM.
  2. If the LLM asks for tools -> run them, add the results to the conversation, go to 1.
  3. If the LLM replies with plain text -> that's the final answer. Stop.

A step limit stops the loop if the model keeps calling tools forever.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Protocol

from pydantic import BaseModel, Field

from app.config import settings
from app.tools import TOOL_SCHEMAS, JobTools

log = logging.getLogger("jobmatch.agent")

MAX_STEPS = 6
SYSTEM_PROMPT = """You are JobMatch AI, a friendly career assistant for students and early-career engineers.
Rules:
- Call get_profile before searching, and respect the user's saved preferences.
- Use search_jobs to find jobs and explain_fit for details on a specific job. Never invent jobs,
  skills or scores: only use what the tools return.
- Call save_preference ONLY when the user says a preference should last ("remember", "always",
  "I only want ..."). A one-time request like "find remote jobs" is not a lasting preference.
- Keep answers short: job title, company, score, and the missing skills that matter most."""


class ToolChatClient(Protocol):
    """Anything that takes messages + tools and returns the assistant's message as a dict
    (with 'content' and maybe 'tool_calls'). Tests use a fake."""

    def chat(self, messages: list[dict], tools: list[dict]) -> dict: ...


class OpenAIToolClient:
    def __init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=settings.api_key, base_url=settings.provider_cfg["base_url"],
                              timeout=settings.timeout_seconds, max_retries=2)
        self._model = settings.model_name
        # How long the model "thinks" first. reasoning_effort is a standard OpenAI-library
        # setting that Gemini maps to its thinking level. Only sent to Gemini, because
        # non-reasoning OpenAI models (like gpt-4o-mini) reject it.
        self._extra = (
            {"reasoning_effort": settings.thinking_level}
            if settings.provider == "gemini" and settings.thinking_level else {}
        )

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self._model, messages=messages, tools=tools, **self._extra
        )
        log.info("Agent LLM step took %.1fs", time.perf_counter() - start)
        # Keep the whole message as returned (some models attach hidden data to
        # tool calls that must be sent back unchanged on the next step).
        return resp.choices[0].message.model_dump(exclude_none=True)


class ToolStep(BaseModel):
    tool: str
    arguments: dict | str
    result: dict | str


class AgentReply(BaseModel):
    reply: str
    steps: list[ToolStep] = Field(default_factory=list, description="Every tool the agent called, in order")


def run_agent(llm: ToolChatClient, tools: JobTools, history: list[dict], user_message: str,
              max_steps: int = MAX_STEPS) -> AgentReply:
    """Run one user turn. `history` is the session's short-term memory; it is updated in place."""
    if not history:
        history.append({"role": "system", "content": SYSTEM_PROMPT})
    history.append({"role": "user", "content": user_message})
    steps: list[ToolStep] = []

    for _ in range(max_steps):
        message = llm.chat(history, TOOL_SCHEMAS)
        message.setdefault("role", "assistant")
        history.append(message)

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:                       # plain text = final answer
            return AgentReply(reply=message.get("content") or "", steps=steps)

        for call in tool_calls:                  # the LLM asked for one or more tools
            name = call["function"]["name"]
            args_json = call["function"].get("arguments") or "{}"
            log.info("Agent calls %s(%s)", name, args_json)
            result_json = tools.execute(name, args_json)
            history.append({"role": "tool", "tool_call_id": call["id"], "content": result_json})
            steps.append(ToolStep(tool=name, arguments=_try_json(args_json), result=_try_json(result_json)))

    return AgentReply(reply="Sorry, I couldn't finish that within the step limit. "
                            "Could you ask in a simpler way?", steps=steps)


def _try_json(text: str) -> dict | str:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else text
    except json.JSONDecodeError:
        return text
