"""LLM client with structured (schema-validated) outputs and self-repair retries.

Flow:
  1. Ask the model for JSON matching a Pydantic schema (JSON mode).
  2. Validate with Pydantic.
  3. If validation fails, send the error back to the model and ask it to fix
     its output (up to `max_retries` times).
"""
from __future__ import annotations

import json
import logging
import time
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import settings

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger("jobmatch.llm")


class ChatClient(Protocol):
    """Anything that turns a list of chat messages into a text reply.
    Lets tests swap in a fake client without calling a real API."""

    def complete(self, messages: list[dict]) -> str: ...


class OpenAICompatibleClient:
    """Works with OpenAI and Gemini (via its OpenAI-compatible endpoint)."""

    def __init__(self) -> None:
        from openai import OpenAI  # imported lazily so tests don't need it

        self._client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.provider_cfg["base_url"],
            timeout=settings.timeout_seconds,  # give up instead of waiting forever
            max_retries=1,                     # network-level retries
        )
        self._model = settings.model_name

    def complete(self, messages: list[dict]) -> str:
        log.info("Calling %s ...", self._model)
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        log.info("LLM replied in %.1fs", time.perf_counter() - start)
        return resp.choices[0].message.content or ""


class StructuredOutputError(RuntimeError):
    pass


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    return text.strip()


def generate_structured(
    client: ChatClient,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    max_retries: int | None = None,
) -> T:
    """Call the LLM and return a validated instance of `schema`."""
    retries = settings.max_retries if max_retries is None else max_retries
    schema_json = json.dumps(schema.model_json_schema(), indent=2)

    messages: list[dict] = [
        {
            "role": "system",
            "content": f"{system_prompt}\n\nReturn ONLY a JSON object that matches "
            f"this JSON Schema:\n{schema_json}",
        },
        {"role": "user", "content": user_prompt},
    ]

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        log.info("Structured output attempt %d of %d", attempt + 1, retries + 1)
        raw = client.complete(messages)
        try:
            return schema.model_validate_json(_strip_code_fences(raw))
        except ValidationError as e:
            last_error = e
            log.warning("Validation failed, asking model to fix it: %s", e.errors()[:3])
            # Self-repair: show the model its output and the exact errors.
            messages += [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": "Your JSON did not match the schema. Errors:\n"
                    f"{e}\nReturn the corrected JSON object only.",
                },
            ]
    raise StructuredOutputError(
        f"LLM output failed validation after {retries + 1} attempts: {last_error}"
    )
